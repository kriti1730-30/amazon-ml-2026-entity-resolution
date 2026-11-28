"""Label-free comparison of two submissions for one country: which matches were added / dropped, and at what
house-number relation (exact = same first number, shifted = sibling offset, other / missing)."""
import os, sys
import numpy as np
import pandas as pd
import pyarrow as pa
from common import id_to_int, WORK
from dataset import record_keys
from features import SIB_DELTAS, FieldStore

ROOT = os.path.dirname(WORK)


def pairs(tag):
    """Read a submission's matching_results.tsv into (s1, rec) pairs."""
    ss, rr = [], []
    with open(os.path.join(ROOT, "submissions", tag, "matching_results.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            s, l = line.rstrip("\n").split("\t")
            if l:
                r = l.split(",")
                ss += [s] * len(r); rr += r
    return pd.DataFrame({"s1": id_to_int(pa.array(ss)), "rec": id_to_int(pa.array(rr))})


def relation(d, c):
    """House-number relation of each pair: exact, sibling-shifted, other or no number."""
    rk = record_keys("test", c, ["source2", "source3"]).set_index("id")
    sk = record_keys("test", c, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(d.rec).to_numpy(); fa = sk.fnum.reindex(d.s1).to_numpy()
    ok = (fb >= 0) & (fa >= 0)
    return np.where(~ok, "no_num", np.where(fb == fa, "exact", np.where(np.isin(fb - fa, list(SIB_DELTAS)), "shifted", "other")))


if __name__ == "__main__":
    a_tag, b_tag, c = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "France"
    s1c = pd.read_parquet(os.path.join(WORK, "norm", "test_source1.parquet"), columns=["id", "country"])
    ids = set(s1c.id[s1c.country == c].to_numpy())
    A, B = pairs(a_tag), pairs(b_tag)
    A, B = A[A.s1.isin(ids)], B[B.s1.isin(ids)]
    m = A.merge(B, how="outer", indicator=True)
    m["rel"] = relation(m, c)
    print(f"[{c}] {a_tag}: {len(A):,} matches | {b_tag}: {len(B):,} matches")
    print(pd.crosstab(m["_merge"].map({"left_only": f"only {a_tag}", "right_only": f"only {b_tag}", "both": "both"}), m.rel))
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    fa = FieldStore("test", ("source1",), c); fb = FieldStore("test", ("source2", "source3"), c)
    for side in ["left_only", "right_only"]:
        x = m[m["_merge"] == side].sample(min(n, (m["_merge"] == side).sum()), random_state=0)
        if len(x) == 0:
            continue
        a = fa.get(x.s1.to_numpy(), ["core", "addr"]); b = fb.get(x.rec.to_numpy(), ["core", "addr"])
        print(f"\n--- sample {side} ---")
        for i in range(len(x)):
            print(f"{x.rel.iloc[i]:8s} | {a['core'][i][:40]:40s} | {b['core'][i][:40]:40s} | {a['addr'][i][:35]:35s} | {b['addr'][i][:35]}")
