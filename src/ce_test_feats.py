"""Rebuild the v11 LightGBM feature matrix for the TEST band rows (needed by the stage-2 LightGBM combiner).

Context features (rank, margin, top1/top2, n_close ...) are per record, so every candidate row of any record that has a
band row is processed (same code path as predict.score_country), then only the band rows are kept, in the row order of
WORK/ce/test_<country>.parquet.   -> WORK/ce/test_<country>_feats.parquet

  python ce_test_feats.py India US
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from common import WORK
from dataset import load_cands, add_context, rank0_edges, record_keys, CTX_COLS
from features import pair_features, PAIR_COLS, _init, FieldStore
from make_trainset import name_df
from robust import robustify
from numedit import numedit_features, NUMEDIT_COLS

CE = os.path.join(WORK, "ce")


def build(c, feats, llr, block_rows=2_000_000, chunk=500_000):
    """Rebuild stage-1 features for one country's TEST band rows (same code path as predict.py)."""
    t0 = time.time()
    band = pd.read_parquet(os.path.join(CE, f"test_{c}.parquet"), columns=["row"]).row.to_numpy()
    cand = load_cands("test", c, 5)
    recs = np.unique(cand.rec.to_numpy()[band])
    keep = np.flatnonzero(np.isin(cand.rec.to_numpy(), recs))              # all rows of band records (contiguous per record)
    edges = rank0_edges(cand)
    nnf = np.load(os.path.join(WORK, "nn", f"test_{c}.npy"))
    ndf, n_s1 = name_df("test", c)
    rkeys = record_keys("test", c, ["source2", "source3"]).set_index("id"); skeys = record_keys("test", c, ["source1"]).set_index("id")
    fs1 = FieldStore("test", ("source1",), c); frec = FieldStore("test", ("source2", "source3"), c)
    pos_in_keep = pd.Series(np.arange(len(keep)), index=keep)
    want = pos_in_keep.reindex(band).to_numpy()                              # band row -> position in `keep`
    out = np.zeros((len(keep), len(feats)), np.float32)
    rec_keep = cand.rec.to_numpy()[keep]
    starts = np.flatnonzero(np.r_[True, rec_keep[1:] != rec_keep[:-1]])
    with Pool(6, initializer=_init, initargs=(llr, ndf, n_s1)) as pool:
        a0 = 0
        while a0 < len(keep):
            i = np.searchsorted(starts, a0 + block_rows)
            b0 = int(starts[i]) if i < len(starts) else len(keep)
            rows = keep[a0:b0]
            blk = cand.iloc[rows].copy()
            add_context(blk, "test", c, edges=edges, rkeys=rkeys, skeys=skeys)
            for s in range(0, len(blk), chunk):
                ch = blk.iloc[s:s + chunk]; r = rows[s:s + chunk]
                a = fs1.get(ch["s1"].to_numpy(), ["core", "legal", "addr", "nums"])
                b = frec.get(ch["rec"].to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
                F = pd.DataFrame(pair_features(a, b, pool=pool), columns=PAIR_COLS)
                for col in CTX_COLS:
                    F[col] = ch[col].to_numpy()
                ne = numedit_features(skeys.fnum.reindex(ch["s1"]).to_numpy(), rkeys.fnum.reindex(ch["rec"]).to_numpy())
                for col in NUMEDIT_COLS:
                    F[col] = ne[col]
                F["nn_logit"] = nnf[r, 0]; F["nn_cos"] = nnf[r, 1]
                robustify(F, n_s1)
                out[a0 + s:a0 + s + len(ch)] = F[feats].to_numpy(np.float32)
            a0 = b0
            print(f"  [test/{c}] features {a0:,}/{len(keep):,} rows of band records  {time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(out[want], columns=feats)
    res.to_parquet(os.path.join(CE, f"test_{c}_feats.parquet"), index=False)
    print(f"test/{c}: {len(res):,} band rows -> test_{c}_feats.parquet  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    meta = json.load(open(os.path.join(WORK, "models", "lgb_v11.json")))
    llr_test = json.load(open(os.path.join(WORK, "llr_test.json")))            # French-aware word log-odds
    for c in sys.argv[1:]:
        build(c, meta["feats"], llr_test if c == "France" else meta["llr"])
