"""Normalize every record of every source (train+test) -> WORK/norm/{split}_{source}.parquet (parallel)."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import WORK, raw_table, id_to_int
from normalize import normalize_name, normalize_address

_D = None


def _init(path):
    """Worker initialiser: load the learned dictionaries once per process."""
    global _D
    _D = json.load(open(path, encoding="utf-8"))


def _work(args):
    """Worker job: normalise one chunk of names and addresses."""
    names, addrs = args
    T, R = _D["translit"], _D["region_alias"]
    out = [normalize_name(n, T) for n in names]
    adr = [normalize_address(a, T, R) for a in addrs]
    return out, adr


def run(split, src, pool, chunk=100_000):
    """Normalise every record of one source file in parallel -> work/norm/<split>_<source>.parquet."""
    t0 = time.time()
    t = raw_table(split, src)
    names, addrs = t["business_name"].to_pylist(), t["business_address"].to_pylist()
    jobs = [(names[i:i + chunk], addrs[i:i + chunk]) for i in range(0, len(names), chunk)]
    cols = {k: [] for k in ["core", "legal", "alt", "web", "nflags", "addr", "nums", "aflags"]}
    for out, adr in pool.imap(_work, jobs):
        c, l, a, w, f = zip(*out)
        cols["core"] += c; cols["legal"] += l; cols["alt"] += a; cols["web"] += w; cols["nflags"] += f
        x, n, af = zip(*adr)
        cols["addr"] += x; cols["nums"] += n; cols["aflags"] += af
    tbl = pa.table({
        "id": id_to_int(t["entity_id"]), "country": t["country"],
        **{k: pa.array(v, pa.string()) for k, v in cols.items() if k not in ("nflags", "aflags")},
        "nflags": pa.array(cols["nflags"], pa.int16()), "aflags": pa.array(cols["aflags"], pa.int8()),
    })
    os.makedirs(os.path.join(WORK, "norm"), exist_ok=True)
    pq.write_table(tbl, os.path.join(WORK, "norm", f"{split}_{src}.parquet"), compression="zstd")
    print(f"{split}_{src}: {tbl.num_rows} rows in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    splits = sys.argv[1:] or ["train", "test"]  # e.g. `python prepare.py test`
    with Pool(6, initializer=_init, initargs=(os.path.join(WORK, "dicts.json"),)) as pool:
        for sp in splits:
            for s in ["source1", "source2", "source3"]:
                run(sp, s, pool)
