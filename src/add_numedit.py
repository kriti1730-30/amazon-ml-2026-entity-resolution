"""Append the house-number edit features (numedit.py) to already-built pair datasets in WORK/ds (no rebuild needed).
Usage: python add_numedit.py train_India train_US val_India val_US pseudo2_France"""
import os, sys, time
import pandas as pd
from common import WORK
from dataset import record_keys
from numedit import numedit_features, NUMEDIT_COLS

if __name__ == "__main__":
    for name in sys.argv[1:]:
        t0 = time.time()
        kind, c = name.split("_", 1)
        split = "test" if kind.startswith("pseudo") else "train"
        path = os.path.join(WORK, "ds", f"{name}.parquet")
        d = pd.read_parquet(path)
        rk = record_keys(split, c, ["source2", "source3"]).set_index("id").fnum
        sk = record_keys(split, c, ["source1"]).set_index("id").fnum
        f = numedit_features(sk.reindex(d.s1).to_numpy(), rk.reindex(d.rec).to_numpy())
        for col in NUMEDIT_COLS:
            d[col] = f[col]
        d.to_parquet(path + ".tmp", index=False); os.replace(path + ".tmp", path)
        print(f"{name}: {len(d):,} rows, trunc share {d.ne_trunc.mean():.4f}, pos-rate among trunc {d.y[d.ne_trunc == 1].mean():.3f}  ({time.time()-t0:.0f}s)", flush=True)
        del d
