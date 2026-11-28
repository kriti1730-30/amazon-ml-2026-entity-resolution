"""Run blocking for a split: every S2/S3 record -> top-K S1 candidates in the same country.
Output WORK/cands_{split}.parquet  (rec, s1, score, rank)   [ids are int64 encoded, see common.id_to_int]
"""
import os, sys, time
import numpy as np
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from common import WORK
from blocking import s1_index, query

FIELDS = ["core", "alt", "web", "addr", "nums"]


def norm_table(split, src, country=None):
    """Read a normalised source table, optionally for one country only."""
    t = pq.read_table(os.path.join(WORK, "norm", f"{split}_{src}.parquet"))
    return t.filter(pc.equal(t["country"], country)) if country else t


def run(split, K=10, max_df=300, step=250_000):
    """Writes WORK/cands/{split}_{country}_{source}.parquet with columns rec, s1, score, rank."""
    t0 = time.time()
    os.makedirs(os.path.join(WORK, "cands"), exist_ok=True)
    countries = sorted(set(pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["country"])["country"].to_pylist()))
    for c in countries:
        todo = [src for src in ["source2", "source3"] if not os.path.exists(os.path.join(WORK, "cands", f"{split}_{c}_{src}.parquet"))]
        if not todo:
            print(f"[{split}/{c}] already done", flush=True)
            continue
        s1 = norm_table(split, "source1", c)
        s1_ids = s1["id"].to_numpy()
        BT, idf = s1_index({f: s1[f].to_pylist() for f in FIELDS}, max_df=max_df)
        del s1
        print(f"[{split}/{c}] S1 index: {len(s1_ids)} rows  {time.time()-t0:.0f}s", flush=True)
        for src in todo:
            out = os.path.join(WORK, "cands", f"{split}_{c}_{src}.parquet")
            r = norm_table(split, src, c)
            writer = None
            for s in range(0, r.num_rows, step):
                ch = r.slice(s, step)
                cols, sc = query(BT, idf, {f: ch[f].to_pylist() for f in FIELDS}, K)
                n = cols.shape[0]
                rec = np.repeat(ch["id"].to_numpy(), K)
                cc = cols.ravel(); ss = sc.ravel(); rk = np.tile(np.arange(K, dtype=np.int8), n)
                m = cc >= 0
                tbl = pa.table({"rec": rec[m], "s1": s1_ids[cc[m]], "score": ss[m], "rank": rk[m]})
                if writer is None:
                    writer = pq.ParquetWriter(out + ".tmp", tbl.schema, compression="zstd")
                writer.write_table(tbl)
            writer.close(); os.replace(out + ".tmp", out)
            print(f"[{split}/{c}] {src}: {r.num_rows} records  {time.time()-t0:.0f}s", flush=True)
            del r
        del BT


if __name__ == "__main__":
    for sp in (sys.argv[1:] or ["train", "test"]):
        run(sp)
