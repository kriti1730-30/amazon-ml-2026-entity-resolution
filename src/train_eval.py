"""Train the pair classifier and evaluate every stage on the leak-free validation set.

Stage metrics printed:
  [blocking]  recall ceiling + oracle macro-F0.5 on validation S1 entities
  [model]     pair ROC-AUC / PR-AUC / logloss
  [decision]  macro-F0.5 (official), precision, recall, singleton accuracy vs threshold, per country
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

from common import WORK, gt_arrays
from dataset import CTX_COLS
from features import PAIR_COLS
from evaluate import macro_f05, blocking_report
from robust import robustify, robust_feats

ROBUST = os.environ.get("ER_ROBUST", "0") == "1"
FEATS = CTX_COLS + PAIR_COLS
if os.environ.get("ER_NUMEDIT", "0") == "1":        # v7: house-number edit types (numedit.py / add_numedit.py)
    from numedit import NUMEDIT_COLS
    FEATS = FEATS + NUMEDIT_COLS
if os.environ.get("ER_NN", "0") == "1":             # v11: Siamese BiLSTM name-match features (nn_pair.py)
    FEATS = FEATS + ["nn_logit", "nn_cos"]
if ROBUST:
    FEATS = robust_feats(FEATS)
DROP_FEATS = [x for x in os.environ.get("ER_DROP", "").split(",") if x]     # v8: e.g. score,rank,margin,top1,top2,n_close
FEATS = [f for f in FEATS if f not in DROP_FEATS]
N_S1_TRAIN = {"India": 883188, "US": 1323633, "France": 259452}   # France = TEST S1 size (pseudo-labelled set)
EXTRA_TRAIN = [x for x in os.environ.get("ER_EXTRA_TRAIN", "").split(",") if x]   # e.g. pseudo_France
DS = os.path.join(WORK, "ds")
COUNTRIES = [c for c in os.environ.get("ER_COUNTRIES", "India,US").split(",") if c]


def load(name):
    """Load the train or val pair set of all countries (robust rescaling if enabled)."""
    parts = []
    for c in COUNTRIES:
        d = pd.read_parquet(os.path.join(DS, f"{name}_{c}.parquet")).assign(country=c)
        if ROBUST:
            robustify(d, N_S1_TRAIN[c])
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


AMBIG = float(os.environ.get("ER_AMBIG", "1.01"))


def decide(df, prob, tau, ambig=None):
    """Each record goes to its single most probable S1 if that probability >= tau, unless the runner-up S1 is also
    likely (p2 >= ambig): then the record is ambiguous and left unmatched (precision first)."""
    ambig = AMBIG if ambig is None else ambig
    d = pd.DataFrame({"rec": df["rec"].to_numpy(), "s1": df["s1"].to_numpy(), "p": prob})
    d = d.sort_values(["rec", "p"], ascending=[True, False])
    r = d.groupby("rec").cumcount().to_numpy()
    p2 = pd.Series(d.p.to_numpy()[r == 1], index=d.rec.to_numpy()[r == 1])
    d = d[r == 0]
    d = d[(d.p >= tau) & (p2.reindex(d.rec).fillna(0).to_numpy() < ambig)]
    return d.s1.to_numpy(), d.rec.to_numpy()


def truth_for(s1_ids):
    """All true (S1, record) pairs of the given S1 entities."""
    rid, rs1 = gt_arrays()
    m = np.isin(rs1, s1_ids)
    return rs1[m], rid[m]


def evaluate_decisions(val, prob, taus, verbose=True):
    """Macro-F0.5, precision, recall and singleton accuracy per country and threshold."""
    res = []
    for c in COUNTRIES + ["ALL"]:
        s1_ids = np.concatenate([np.load(os.path.join(DS, f"val_s1_{x}.npy")) for x in (COUNTRIES if c == "ALL" else [c])])
        ts1, trec = truth_for(s1_ids)
        v = val if c == "ALL" else val[val.country == c]
        pv = prob if c == "ALL" else prob[(val.country == c).to_numpy()]
        for tau in taus:
            ps1, prec = decide(v, pv, tau)
            r = macro_f05(s1_ids, ps1, prec, ts1, trec)
            r.update(country=c, tau=tau); res.append(r)
    out = pd.DataFrame(res)
    if verbose:
        print(out[["country", "tau", "macro_F0.5", "macro_P(non-singleton, predicted)", "macro_R(non-singleton)",
                   "singleton_acc", "pair_precision", "pair_recall"]].round(4).to_string(index=False))
    return out


def main():
    """Train the stage-1 LightGBM, report every stage metric on validation, pick the threshold
    and save the model to work/models/.
    """
    t0 = time.time()
    tr, val = load("train"), load("val")
    for name in EXTRA_TRAIN:                     # self-training pairs for an unlabelled country
        c = name.split("_", 1)[1]
        x = pd.read_parquet(os.path.join(DS, f"{name}.parquet")).assign(country=c)
        if ROBUST:
            robustify(x, N_S1_TRAIN[c])
        tr = pd.concat([tr, x[tr.columns.intersection(x.columns)]], ignore_index=True)
        print(f"added {name}: {len(x):,} pairs (pos {x.y.mean():.3f})")
    print(f"train pairs {len(tr):,} (pos {tr.y.mean():.3f}) | val pairs {len(val):,} (pos {val.y.mean():.3f})")
    # ---- blocking stage on validation entities
    for c in COUNTRIES:
        s1_ids = np.load(os.path.join(DS, f"val_s1_{c}.npy")); ts1, trec = truth_for(s1_ids)
        v = val[val.country == c]
        br = blocking_report(s1_ids, v.s1.to_numpy(), v.rec.to_numpy(), ts1, trec, n_records=1)
        print(f"[blocking/{c}] recall ceiling {br['pair_recall(ceiling)']:.4f} | oracle macro-F0.5 {br['oracle_macro_F0.5']:.4f} | cands/S1 {br['cands_per_S1']:.1f}")
    # ---- model
    params = dict(objective="binary", learning_rate=float(os.environ.get("ER_LR", 0.05)),
                  num_leaves=int(os.environ.get("ER_LEAVES", 127)), min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12)
    dtr = lgb.Dataset(tr[FEATS], tr.y); dva = lgb.Dataset(val[FEATS], val.y, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=int(os.environ.get("ER_ROUNDS", 800)), valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
    p = m.predict(val[FEATS], num_iteration=m.best_iteration)
    print(f"[model] best_iter {m.best_iteration} | ROC-AUC {roc_auc_score(val.y, p):.5f} | PR-AUC {average_precision_score(val.y, p):.5f} | logloss {log_loss(val.y, p):.5f}  ({time.time()-t0:.0f}s)")
    imp = pd.Series(m.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    print("[model] top features by gain:\n", (imp / imp.sum()).head(25).round(4).to_string())
    # ---- decision
    out = evaluate_decisions(val, p, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    best = out[out.country == "ALL"].sort_values("macro_F0.5").iloc[-1]
    print(f"[decision] best tau {best.tau} -> macro-F0.5 {best['macro_F0.5']:.4f}")
    os.makedirs(os.path.join(WORK, "models"), exist_ok=True)
    tag = os.environ.get("ER_TAG", "v1")
    llr_path = os.path.join(WORK, "llr.json")
    llr = json.load(open(llr_path)) if os.path.exists(llr_path) else {}
    m.save_model(os.path.join(WORK, "models", f"lgb_{tag}.txt"), num_iteration=m.best_iteration)
    json.dump({"tau": float(best.tau), "feats": FEATS, "llr": llr, "best_iter": m.best_iteration,
               "robust": ROBUST, "ambig": AMBIG, "nn_model": os.environ.get("ER_NN_MODEL", "model")},
              open(os.path.join(WORK, "models", f"lgb_{tag}.json"), "w"))
    np.save(os.path.join(WORK, "models", f"val_pred_{tag}.npy"), p)


if __name__ == "__main__":
    main()
