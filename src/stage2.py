"""Stage-2 combiner: LightGBM probability + cross-encoder logit -> final probability on the uncertain band.

  python stage2.py <arch> <out_tag> [--france]
    1. val band (ce/val.parquet + ce/val__<arch>.npy): combiner = logistic regression on
       [logit(p_lgb), ce_logit, logit*ce, country], 2-fold cross-fitted by S1 id -> out-of-fold probabilities replace
       the band rows of v11's val predictions -> WORK/models/val_pred_<out_tag>.npy (+ .json copy of lgb_v11.json),
       so train_eval-style metrics and shift_sim.py can compare it with v11 directly.
    2. test: combiner fitted on the whole val band, applied to ce/test_<c>.parquet rows -> WORK/scored/<out_tag>_<c>.parquet
       (India/US from v11; France from v6b, and only re-scored with --france because the val band has no French pairs).
"""
import json, os, shutil, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import WORK

CE = os.path.join(WORK, "ce")


def design(df, ce):
    """Design matrix of the simple logistic combiner (stage-1 logit, cross-encoder logit, ...)."""
    z = np.log(np.clip(df.p_lgb.to_numpy(), 1e-6, 1 - 1e-6) / (1 - np.clip(df.p_lgb.to_numpy(), 1e-6, 1 - 1e-6)))
    return np.column_stack([z, ce, z * ce, (df.country == "India").to_numpy().astype(float)])


if __name__ == "__main__":
    arch, tag = sys.argv[1], sys.argv[2]
    do_france = "--france" in sys.argv
    val = pd.read_parquet(os.path.join(CE, "val.parquet"), columns=["s1", "rec", "y", "country", "p_lgb", "row"])
    ce = np.load(os.path.join(CE, f"val__{arch}.npy"))
    X, y = design(val, ce), val.y.to_numpy()
    fold = (val.s1.to_numpy() // 7) % 2
    oof = np.zeros(len(val))
    for f in [0, 1]:
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(X[fold != f], y[fold != f])
        oof[fold == f] = lr.predict_proba(X[fold == f])[:, 1]
    ll = lambda p: -np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))
    from sklearn.metrics import roc_auc_score
    ce_p = 1 / (1 + np.exp(-ce))
    print(f"val band {len(val):,} pairs | AUC lgb {roc_auc_score(y, val.p_lgb):.5f}  ce {roc_auc_score(y, ce):.5f}  combined {roc_auc_score(y, oof):.5f}")
    print(f"               logloss lgb {ll(val.p_lgb.to_numpy()):.5f}  ce {ll(ce_p):.5f}  combined {ll(oof):.5f}")
    base = np.load(os.path.join(WORK, "models", "val_pred_v11.npy")).copy()
    base[val.row.to_numpy()] = oof
    np.save(os.path.join(WORK, "models", f"val_pred_{tag}.npy"), base)
    shutil.copy(os.path.join(WORK, "models", "lgb_v11.json"), os.path.join(WORK, "models", f"lgb_{tag}.json"))
    # ---- evaluate like train_eval (macro-F0.5 per tau) on the full validation set
    os.environ.setdefault("ER_AMBIG", "0.5")
    from train_eval import load, evaluate_decisions
    v = load("val")[["rec", "s1", "y", "country"]]
    print("\nv11 (LightGBM only):"); evaluate_decisions(v, np.load(os.path.join(WORK, "models", "val_pred_v11.npy")), [0.6, 0.7, 0.75, 0.8])
    print(f"\n{tag} (LightGBM + cross-encoder on the band):"); evaluate_decisions(v, base, [0.6, 0.7, 0.75, 0.8])
    # ---- test
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    json.dump({"coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(), "arch": arch},
              open(os.path.join(CE, f"combiner_{tag}.json"), "w"))
    if not all(os.path.exists(os.path.join(CE, f"test_{c}__{arch}.npy")) for c in ["India", "US"]):
        print("test cross-encoder scores not available yet - validation evaluation only"); sys.exit(0)
    for c, src in [("India", "v11"), ("US", "v11"), ("France", "v6b")]:
        d = pd.read_parquet(os.path.join(WORK, "scored", f"{src}_{c}.parquet"))
        if c != "France" or do_france:
            t = pd.read_parquet(os.path.join(CE, f"test_{c}.parquet"), columns=["country", "p_lgb", "row"])
            tce = np.load(os.path.join(CE, f"test_{c}__{arch}.npy"))
            p = d.p.to_numpy().copy(); p[t.row.to_numpy()] = lr.predict_proba(design(t, tce))[:, 1]
            d["p"] = p.astype(np.float32)
        d.to_parquet(os.path.join(WORK, "scored", f"{tag}_{c}.parquet"), index=False)
        print(f"test/{c}: wrote scored/{tag}_{c}.parquet ({'re-scored band' if (c != 'France' or do_france) else f'copied {src}'})")
