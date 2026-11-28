"""Stage-2 LightGBM combiner on the uncertain band: all v11 LightGBM features + p_lgb logit + cross-encoder logit(s).
Learns WHEN to trust the cross-encoder (e.g. more when names differ, less when the address is missing).

  python stage2_lgb.py <arch[,arch2]> <out_tag> [--france]           # fit on the validation band + apply to test
  python stage2_lgb.py <arch[,arch2]> <out_tag> --apply [--france]   # apply the saved WORK/ce/stage2_<tag>.txt only

Fit: 2-fold cross-fitting on the validation band, grouped by record, so the reported validation score stays
out-of-sample; writes WORK/models/val_pred_<tag>.npy (+ lgb_<tag>.json copy) for shift_sim.py, then refits on the whole
band -> WORK/ce/stage2_<tag>.txt.
Apply (needs WORK/ce/test_<c>.parquet, test_<c>__<arch>.npy, test_<c>_feats.parquet from ce_test_feats.py):
re-scores the band rows of v11 (India/US) -> WORK/scored/<tag>_<country>.parquet; France is copied from v6b unless --france.
"""
import os, shutil, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import WORK

CE = os.path.join(WORK, "ce")
os.environ.setdefault("ER_ROBUST", "1"); os.environ.setdefault("ER_NUMEDIT", "1"); os.environ.setdefault("ER_NN", "1")
os.environ.setdefault("ER_AMBIG", "0.5")
from train_eval import load, FEATS, evaluate_decisions                     # noqa: E402

PARAMS = dict(objective="binary", learning_rate=float(os.environ.get("ER_S2_LR", 0.03)),
              num_leaves=int(os.environ.get("ER_S2_LEAVES", 31)), min_data_in_leaf=int(os.environ.get("ER_S2_MINDATA", 200)),
              feature_fraction=float(os.environ.get("ER_S2_FF", 0.8)), bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1,
              num_threads=int(os.environ.get("ER_S2_THREADS", 4)), seed=int(os.environ.get("ER_S2_SEED", 0)))
DROPZ = os.environ.get("ER_S2_DROPZ", "0") == "1"      # experiment: stage-2 without the stage-1 logit (and its context)
ROUNDS = int(os.environ.get("ER_S2_ROUNDS", 600))
PLAIN = [x for x in os.environ.get("ER_S2PLAIN", "").split(",") if x]   # extra per-row features without record context
                                                                          # (e.g. brand: ce/{val,test_<c>}__brand.npy)


def logit(p):
    """Numerically safe logit of a probability."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def add_context_ce(X, rec, cols):
    """Record-level competition features inside the band: for each score column, the best value among the record's
    OTHER band candidates, this pair's rank within the record and its margin to the best alternative."""
    if os.environ.get("ER_S2CTX", "1") != "1":
        return X
    g = pd.Series(rec)
    for col in cols:
        v = pd.Series(X[col].to_numpy())
        grp = v.groupby(g.to_numpy())
        top1 = grp.transform("max").to_numpy()
        cnt = grp.transform("size").to_numpy()
        # second best within the record
        srt = pd.DataFrame({"r": rec, "v": v.to_numpy()}).sort_values(["r", "v"], ascending=[True, False])
        second = srt.groupby("r").v.nth(1)
        second = pd.Series(second.to_numpy(), index=srt.r.to_numpy()[srt.groupby("r").cumcount().to_numpy() == 1])
        sec = pd.Series(rec).map(second).fillna(-20).to_numpy()
        vv = v.to_numpy()
        other_best = np.where(vv >= top1, sec, top1)
        X[f"{col}_other_best"] = np.where(cnt > 1, other_best, -20)
        X[f"{col}_margin"] = vv - X[f"{col}_other_best"].to_numpy()
        X[f"{col}_rank"] = grp.rank(ascending=False, method="min").to_numpy()
    return X


def fit(arches, tag):
    """Fit the stage-2 LightGBM combiner on the validation band (2-fold record-grouped CV report),
    then refit on the whole band.
    """
    vb = pd.read_parquet(os.path.join(CE, "val.parquet"), columns=["s1", "rec", "y", "country", "p_lgb", "row"])
    val = load("val")
    X = val.iloc[vb.row.to_numpy()][FEATS].reset_index(drop=True)
    X["z_lgb"] = logit(vb.p_lgb.to_numpy())
    for a in arches:
        X[f"ce_{a}"] = np.load(os.path.join(CE, f"val__{a}.npy"))
    X = add_context_ce(X, vb.rec.to_numpy(), ["z_lgb"] + [f"ce_{a}" for a in arches])
    for a in PLAIN:
        X[f"x_{a}"] = np.load(os.path.join(CE, f"val__{a}.npy"))
    if DROPZ:
        X = X.drop(columns=[c for c in X.columns if c.startswith("z_lgb")])
    y = vb.y.to_numpy()
    fold = (vb.rec.to_numpy() // 7) % 2 if os.environ.get("ER_S2FOLD", "rec") == "rec" else (vb.s1.to_numpy() // 7) % 2
    oof = np.zeros(len(vb))
    for f in [0, 1]:
        m = lgb.train(PARAMS, lgb.Dataset(X[fold != f], y[fold != f]), ROUNDS)
        oof[fold == f] = m.predict(X[fold == f])
    from sklearn.metrics import roc_auc_score
    print(f"val band {len(vb):,}: AUC lgb {roc_auc_score(y, vb.p_lgb):.5f} -> stage-2 LGB {roc_auc_score(y, oof):.5f}")
    base = np.load(os.path.join(WORK, "models", "val_pred_v11.npy")).copy(); base[vb.row.to_numpy()] = oof
    np.save(os.path.join(WORK, "models", f"val_pred_{tag}.npy"), base)
    shutil.copy(os.path.join(WORK, "models", "lgb_v11.json"), os.path.join(WORK, "models", f"lgb_{tag}.json"))
    print(f"\n{tag} (stage-2 LightGBM on the band):"); evaluate_decisions(val[["rec", "s1", "y", "country"]], base, [0.6, 0.7, 0.75, 0.8])
    m = lgb.train(PARAMS, lgb.Dataset(X, y), ROUNDS)
    m.save_model(os.path.join(CE, f"stage2_{tag}.txt"))
    imp = pd.Series(m.feature_importance("gain"), index=list(X.columns)).sort_values(ascending=False)
    print("stage-2 top features:", (imp / imp.sum()).head(8).round(3).to_dict())
    return m


def apply(m, arches, tag, do_france):
    """Apply the stage-2 combiner to the test band and write updated probabilities."""
    cols = m.feature_name()
    need = [os.path.join(CE, f"test_{c}__{a}.npy") for c in ["India", "US"] for a in arches] + \
           [os.path.join(CE, f"test_{c}_feats.parquet") for c in ["India", "US"]]
    if not all(os.path.exists(f) for f in need):
        print("test inputs missing (CE scores and/or ce_test_feats.py output) - validation only"); return
    for c, src in [("India", "v11"), ("US", "v11"), ("France", "v6b")]:
        d = pd.read_parquet(os.path.join(WORK, "scored", f"{src}_{c}.parquet"))
        if c != "France" or do_france:
            t = pd.read_parquet(os.path.join(CE, f"test_{c}.parquet"), columns=["p_lgb", "row"])
            Xt = pd.read_parquet(os.path.join(CE, f"test_{c}_feats.parquet"))
            Xt["z_lgb"] = logit(t.p_lgb.to_numpy())
            for a in arches:
                Xt[f"ce_{a}"] = np.load(os.path.join(CE, f"test_{c}__{a}.npy"))
            if any(col.endswith("_other_best") for col in cols):
                recs = d.rec.to_numpy()[t.row.to_numpy()]
                Xt = add_context_ce(Xt, recs, ["z_lgb"] + [f"ce_{a}" for a in arches])
            for col in cols:
                if col.startswith("x_"):
                    Xt[col] = np.load(os.path.join(CE, f"test_{c}__{col[2:]}.npy"))
            p = d.p.to_numpy().copy(); p[t.row.to_numpy()] = m.predict(Xt[cols])
            d["p"] = p.astype(np.float32)
        d.to_parquet(os.path.join(WORK, "scored", f"{tag}_{c}.parquet"), index=False)
        print(f"test/{c}: wrote scored/{tag}_{c}.parquet")


if __name__ == "__main__":
    arches, tag = sys.argv[1].split(","), sys.argv[2]
    if "--apply" in sys.argv:
        model = lgb.Booster(model_file=os.path.join(CE, f"stage2_{tag}.txt"))
    else:
        model = fit(arches, tag)
    if "--val-only" not in sys.argv:
        apply(model, arches, tag, "--france" in sys.argv)
