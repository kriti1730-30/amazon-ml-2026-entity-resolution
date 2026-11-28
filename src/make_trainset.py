"""Build training / validation pair sets from TRAIN blocking output.

Validation protocol (leak-free, complete for macro-F0.5):
  val S1 = S1 ids with id % 100 < VAL_PCT; val records = every record having ANY val S1 among its candidates
  (so the 'one S1 per record' decision sees all of its candidates). Training records = records touching no
  val S1, subsampled to TRAIN_RECS per country.
"""
import gc, json, os, sys, time
import pyarrow.compute as pc
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import WORK, gt_arrays, lookup
from dataset import load_cands, add_context, fetch_fields, rank0_edges, record_keys, CTX_COLS
from features import pair_features, PAIR_COLS, _init

K = int(os.environ.get("ER_K", 5))
VAL_PCT = 3
TRAIN_RECS = int(os.environ.get("ER_TRAIN_RECS", 450_000))
A_FIELDS = ["core", "legal", "addr", "nums"]
B_FIELDS = ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"]


def featurize(split, country, c, pool):
    """Attach all pairwise features to a candidate table."""
    a = fetch_fields(split, country, c["s1"].to_numpy(), ["source1"], A_FIELDS)
    b = fetch_fields(split, country, c["rec"].to_numpy(), ["source2", "source3"], B_FIELDS)
    X = pair_features(a, b, pool=pool)
    for i, col in enumerate(PAIR_COLS):
        c[col] = X[:, i]
    return c


def name_df(split, country):
    """Document frequency of S1 core-name tokens in this country (for IDF-based name features)."""
    from collections import Counter
    t = pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["country", "core"])
    t = t.filter(pc.equal(t["country"], country))
    cnt = Counter()
    for c in t["core"].to_pylist():
        cnt.update(set(c.split()))
    return dict(cnt), t.num_rows


LLR = json.load(open(os.path.join(WORK, "llr.json"))) if os.path.exists(os.path.join(WORK, "llr.json")) else {}


def main(countries=("India", "US")):
    """Build leak-free train / validation pair sets per country (validation = records touching
    held-out S1 entities; training = records touching none).
    """
    t0 = time.time()
    rid, rs1 = gt_arrays()
    os.makedirs(os.path.join(WORK, "ds"), exist_ok=True)
    for country in countries:
      ndf, n_s1 = name_df("train", country)
      with Pool(6, initializer=_init, initargs=(LLR, ndf, n_s1)) as pool:
            c = load_cands("train", country, K)
            edges = rank0_edges(c)
            rkeys = record_keys("train", country, ["source2", "source3"]).set_index("id")
            skeys = record_keys("train", country, ["source1"]).set_index("id")
            print(f"[{country}] cands {len(c):,} rows {time.time()-t0:.0f}s", flush=True)
            starts = np.flatnonzero(c["rank"].to_numpy() == 0)
            lens = np.diff(np.append(starts, len(c)))
            touch = np.maximum.reduceat((c["s1"].to_numpy() % 100 < VAL_PCT).astype(np.int8), starts)
            touch_row = np.repeat(touch, lens).astype(bool)
            val = c[touch_row].copy()
            rest_recs = c["rec"].to_numpy()[starts][touch == 0]
            rng = np.random.default_rng(0)
            pick = rng.choice(rest_recs, size=min(TRAIN_RECS, len(rest_recs)), replace=False)
            tr = c[c["rec"].isin(pick)].copy()
            del c; gc.collect()
            for d in (val, tr):
                add_context(d, "train", country, edges=edges, rkeys=rkeys, skeys=skeys)
                d["y"] = (lookup(rid, rs1, d["rec"].to_numpy()) == d["s1"].to_numpy()).astype(np.int8)
            del edges, rkeys, skeys; gc.collect()
            # all val S1 entities (incl. singletons / no-candidate ones) for the macro metric
            s1 = pq.read_table(os.path.join(WORK, "norm", "train_source1.parquet"), columns=["id", "country"]).to_pandas()
            vs1 = s1[(s1.country == country) & (s1.id % 100 < VAL_PCT)].id.to_numpy()
            np.save(os.path.join(WORK, "ds", f"val_s1_{country}.npy"), vs1)
            for name, d in [("val", val), ("train", tr)]:
                featurize("train", country, d, pool)
                d.to_parquet(os.path.join(WORK, "ds", f"{name}_{country}.parquet"), index=False)
                print(f"[{country}] {name}: {len(d):,} pairs, {d.rec.nunique():,} records, pos rate {d.y.mean():.3f}  {time.time()-t0:.0f}s", flush=True)
            del val, tr; gc.collect()


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("India", "US"))
