import os, numpy as np, pandas as pd
from common import WORK
from dataset import record_keys
from features import SIB_DELTAS
def rel_of(fa, fb):
    """House-number relation including the 'truncated number' case."""
    ok = (fa >= 0) & (fb >= 0)
    trunc = ok & (fa >= 10) & (fb == fa // 10)
    sib = ok & np.isin(fb - fa, list(SIB_DELTAS))
    return np.where(~ok, "no_num", np.where(fb == fa, "exact", np.where(trunc, "TRUNC", np.where(sib, "shifted", "other"))))
def best(d):
    """Each record's best candidate and the runner-up probability."""
    o = d.sort_values(["rec", "p"], ascending=[True, False]); r = o.groupby("rec").cumcount().to_numpy()
    t = o[r == 0].set_index("rec"); t["p2"] = pd.Series(o.p.to_numpy()[r == 1], index=o.rec.to_numpy()[r == 1]).reindex(t.index).fillna(0)
    return t
allp = np.load(os.path.join(WORK, "models", "val_pred_v3.npy")); off = 0
for c in ["India", "US"]:
    v = pd.read_parquet(os.path.join(WORK, "ds", f"val_{c}.parquet"), columns=["rec", "s1", "y"]); v["p"] = allp[off:off + len(v)]; off += len(v)
    rk = record_keys("train", c, ["source2", "source3"]).set_index("id"); sk = record_keys("train", c, ["source1"]).set_index("id")
    # all candidate pairs: truth by relation
    v["rel"] = rel_of(sk.fnum.reindex(v.s1).to_numpy(), rk.fnum.reindex(v.rec).to_numpy())
    t = best(v); acc = (t.p >= .7) & (t.p2 < .5)
    g = t.groupby("rel")
    print(f"\n[val/{c}] best candidate by relation: n, P(true), accepted, precision of accepted, FP count")
    print(pd.DataFrame({"n": g.size(), "true": g.y.mean(), "acc": g.apply(lambda z: acc[z.index].sum()),
                        "prec": g.apply(lambda z: z.y[acc[z.index]].mean()), "FP": g.apply(lambda z: (acc[z.index] & (z.y == 0)).sum())}).round(4).to_string())
for c, tag in [("India", "v3"), ("US", "v3"), ("France", "v6b")]:
    d = pd.read_parquet(os.path.join(WORK, "scored", f"{tag}_{c}.parquet"), columns=["rec", "s1", "p"])
    t = best(d); acc = (t.p >= .7) & (t.p2 < .5)
    rk = record_keys("test", c, ["source2", "source3"]).set_index("id"); sk = record_keys("test", c, ["source1"]).set_index("id")
    t["rel"] = rel_of(sk.fnum.reindex(t.s1).to_numpy(), rk.fnum.reindex(t.index).to_numpy())
    x = t[t.rel == "TRUNC"]
    print(f"[test/{c}] TRUNC best-candidate records {len(x):,}, accepted {acc[x.index].sum():,}")
