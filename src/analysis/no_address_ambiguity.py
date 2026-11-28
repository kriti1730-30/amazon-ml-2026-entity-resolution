"""No-number records whose best S1 has the same core name: acceptance vs how many S1 share that core name.
Test: all countries. Val (labelled, US/India): also the true rate."""
import os, numpy as np, pandas as pd, pyarrow.parquet as pq
from common import WORK
from dataset import record_keys
from features import FieldStore
def best(d):
    """Each record's best candidate and the runner-up probability."""
    o = d.sort_values(["rec", "p"], ascending=[True, False]); r = o.groupby("rec").cumcount().to_numpy()
    t = o[r == 0].set_index("rec"); t["p2"] = pd.Series(o.p.to_numpy()[r == 1], index=o.rec.to_numpy()[r == 1]).reindex(t.index).fillna(0)
    return t
def prof(split, c, t, label=None):
    """How often number-less records have a name shared by several S1 entities."""
    s1 = pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["country", "core"]).to_pandas()
    cnt = s1[s1.country == c].core.value_counts()
    rk = record_keys(split, c, ["source2", "source3"]).set_index("id")
    t = t[rk.fnum.reindex(t.index).to_numpy() < 0]
    a = FieldStore(split, ("source1",), c).get(t.s1.to_numpy(), ["core"])["core"]
    b = FieldStore(split, ("source2", "source3"), c).get(t.index.to_numpy(), ["core", "addr"])
    same = np.array([x == y for x, y in zip(a, b["core"])]); empty = np.array([len(x.strip()) == 0 for x in b["addr"]])
    n = np.array([cnt.get(x, 0) for x in a])
    t = t[same & empty].assign(n_same=n[same & empty])
    t["bucket"] = pd.cut(t.n_same, [0, 1, 2, 3, 5, 10, 10**6], labels=["1", "2", "3", "4-5", "6-10", ">10"])
    g = t.groupby("bucket", observed=True)
    out = pd.DataFrame({"n": g.size(), "acc": g.apply(lambda z: ((z.p >= .7) & (z.p2 < .5)).mean())})
    if label is not None:
        out["true"] = g.apply(lambda z: z.y.mean())
    return out
for c, tag in [("India", "v3"), ("US", "v3"), ("France", "v6b")]:
    t = best(pd.read_parquet(os.path.join(WORK, "scored", f"{tag}_{c}.parquet"), columns=["rec", "s1", "p"]))
    print(f"\n[test/{c}] empty-address record, core name identical to best S1; by #S1 sharing that name\n", prof("test", c, t).round(3).T.to_string())
allp = np.load(os.path.join(WORK, "models", "val_pred_v3.npy")); off = 0
for c in ["India", "US"]:
    v = pd.read_parquet(os.path.join(WORK, "ds", f"val_{c}.parquet"), columns=["rec", "s1", "y"]); v["p"] = allp[off:off + len(v)]; off += len(v)
    print(f"\n[val/{c}] same, with true rate\n", prof("train", c, best(v), label=True).round(3).T.to_string())
