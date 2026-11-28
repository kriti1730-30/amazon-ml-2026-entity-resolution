"""Where is macro-F0.5 lost on val (v3 decisions @0.7/0.5)? Counterfactual fixes + blocking recall by K."""
import os, numpy as np, pandas as pd
from common import WORK
from train_eval import decide, truth_for, DS
from evaluate import macro_f05
from dataset import load_cands
allp = np.load(os.path.join(WORK, "models", "val_pred_v3.npy")); off = 0
for c in ["India", "US"]:
    v = pd.read_parquet(os.path.join(DS, f"val_{c}.parquet"), columns=["rec", "s1", "y"])
    v["p"] = allp[off:off + len(v)]; off += len(v)
    s1_ids = np.load(os.path.join(DS, f"val_s1_{c}.npy")); ts1, trec = truth_for(s1_ids)
    ps1, prec = decide(v, v.p.to_numpy(), 0.7, 0.5)
    T = pd.DataFrame({"s1": ts1, "rec": trec}); P = pd.DataFrame({"s1": ps1, "rec": prec}); P = P[P.s1.isin(s1_ids)]
    tset = set(zip(T.s1, T.rec)); cset = set(zip(v.s1, v.rec)); pset = set(zip(P.s1, P.rec))
    base = macro_f05(s1_ids, P.s1, P.rec, T.s1, T.rec)["macro_F0.5"]
    TP = P[[x in tset for x in zip(P.s1, P.rec)]]
    FPm = ~P.apply(lambda r: (r.s1, r.rec) in tset, axis=1) if False else ~np.array([x in tset for x in zip(P.s1, P.rec)])
    miss_blk = T[[x not in cset for x in zip(T.s1, T.rec)]]
    miss_mod = T[[(x in cset) and (x not in pset) for x in zip(T.s1, T.rec)]]
    f = lambda Q: macro_f05(s1_ids, Q.s1, Q.rec, T.s1, T.rec)["macro_F0.5"]
    no_fp = P[~FPm]
    print(f"\n[{c}] val S1 {len(s1_ids):,} | macro-F0.5 {base:.5f} | true pairs {len(T):,} | pred {len(P):,} | FP {FPm.sum():,} | FN in cands {len(miss_mod):,} | FN not in cands {len(miss_blk):,}")
    print(f"  fix all FP            -> {f(no_fp):.5f}  (+{f(no_fp)-base:.5f})")
    print(f"  fix FN inside cands   -> {f(pd.concat([P, miss_mod])):.5f}  (+{f(pd.concat([P, miss_mod]))-base:.5f})")
    print(f"  fix blocking misses   -> {f(pd.concat([P, miss_blk])):.5f}  (+{f(pd.concat([P, miss_blk]))-base:.5f})")
    # blocking recall by K from the stored top-10 (records touching val S1s)
    k10 = load_cands("train", c, 10)
    k10 = k10[k10.s1.isin(s1_ids)]
    rk = dict(zip(zip(k10.s1, k10["rank"]), [0]*0))  # unused
    m = T.merge(k10[["s1", "rec", "rank"]], on=["s1", "rec"], how="left")
    print("  true-pair recall by K:", " ".join(f"K{k}={(m['rank'] < k).mean():.4f}" for k in [1, 2, 3, 5, 7, 10]))
    miss_blk.to_parquet(os.path.join(WORK, f"_miss_blk_{c}.parquet")); miss_mod.to_parquet(os.path.join(WORK, f"_miss_mod_{c}.parquet"))
    P[FPm].to_parquet(os.path.join(WORK, f"_fp_{c}.parquet"))
