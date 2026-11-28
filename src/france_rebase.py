"""Re-apply the saved stage-2 model to the France band with a NEW France base model (its probability is the stage-2
input z_lgb and the record-context input). Band rows stay those of ce/test_France.parquet (their cross-encoder scores
exist); all other rows keep the new base model's probability.

  python france_rebase.py <base_tag> <stage2_tag> <out_tag> [arches=esim,hf]
    e.g. python france_rebase.py v18f v15 v18s   -> WORK/scored/v18s_France.parquet
"""
import os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import WORK
from stage2_lgb import logit, add_context_ce

CE = os.path.join(WORK, "ce"); SC = os.path.join(WORK, "scored")

if __name__ == "__main__":
    base, s2, out = sys.argv[1], sys.argv[2], sys.argv[3]
    arches = (sys.argv[4] if len(sys.argv) > 4 else "esim,hf").split(",")
    m = lgb.Booster(model_file=os.path.join(CE, f"stage2_{s2}.txt")); cols = m.feature_name()
    d = pd.read_parquet(os.path.join(SC, f"{base}_France.parquet"))
    t = pd.read_parquet(os.path.join(CE, "test_France.parquet"), columns=["row"])
    rows = t.row.to_numpy()
    X = pd.read_parquet(os.path.join(CE, "test_France_feats.parquet"))
    X["z_lgb"] = logit(d.p.to_numpy()[rows])
    for a in arches:
        X[f"ce_{a}"] = np.load(os.path.join(CE, f"test_France__{a}.npy"))
    if any(c.endswith("_other_best") for c in cols):
        X = add_context_ce(X, d.rec.to_numpy()[rows], ["z_lgb"] + [f"ce_{a}" for a in arches])
    for col in cols:
        if col.startswith("x_"):
            X[col] = np.load(os.path.join(CE, f"test_France__{col[2:]}.npy"))
    p = d.p.to_numpy().copy(); p[rows] = m.predict(X[cols])
    o = d.copy(); o["p"] = p.astype(np.float32)
    o.to_parquet(os.path.join(SC, f"{out}_France.parquet"), index=False)
    print(f"wrote scored/{out}_France.parquet (stage-2 {s2} on base {base}, {len(rows):,} band rows)")
