"""Robustness of the threshold to the test-set shift (more sibling distractors per S1 than train).
Distractor-caused false positives are scaled by factor f; macro-F0.5 recomputed per tau."""
import os, sys
import numpy as np, pandas as pd
from common import WORK, gt_arrays, lookup
from train_eval import DS, COUNTRIES, truth_for
from evaluate import per_entity_f05
from decide_opt import assign

tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
val = pd.concat([pd.read_parquet(os.path.join(DS, f"val_{c}.parquet"), columns=["rec", "s1"]) for c in COUNTRIES], ignore_index=True)
p = np.load(os.path.join(WORK, "models", f"val_pred_{tag}.npy"))
s1_ids = np.concatenate([np.load(os.path.join(DS, f"val_s1_{c}.npy")) for c in COUNTRIES])
ts1, trec = truth_for(s1_ids)
ntrue = pd.Series(ts1).value_counts().reindex(s1_ids).fillna(0).to_numpy()
rid, rs1 = gt_arrays()
d = assign(val.rec.to_numpy(), val.s1.to_numpy(), p)
d["true"] = lookup(rid, rs1, d.rec.to_numpy())
d = d[d.s1.isin(s1_ids)]
rows = []
for tau in [float(t) for t in os.environ.get("ER_TAUS", "0.5,0.6,0.7,0.75,0.8,0.85,0.9").split(",")]:
    x = d[d.p >= tau]
    g = pd.DataFrame({"s1": x.s1, "tp": (x.true == x.s1).astype(int), "fd": (x.true < 0).astype(int),
                      "fo": ((x.true >= 0) & (x.true != x.s1)).astype(int)}).groupby("s1").sum().reindex(s1_ids).fillna(0)
    r = {"tau": tau}
    for f in [1.0, 1.6, 2.0]:
        npred = g.tp + g.fo + f * g.fd
        F, _, _ = per_entity_f05(npred.to_numpy(), ntrue, g.tp.to_numpy())
        r[f"F0.5 (distractor x{f})"] = F.mean()
    rows.append(r)
print(pd.DataFrame(rows).round(5).to_string(index=False))
