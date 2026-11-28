"""Shared paths and small I/O helpers.

All heavy data is kept as Parquet (string columns, no NA coercion) to keep RAM low.
Paths can be overridden with environment variables ER_DATA (raw dataset dir) and ER_WORK (scratch/artifacts dir).
"""
import os
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # repository root (parent of src/)
DATA = os.environ.get("ER_DATA", os.path.join(ROOT, "student_resource", "dataset"))
WORK = os.environ.get("ER_WORK", os.path.join(ROOT, "work"))
OUT = os.environ.get("ER_OUT", os.path.join(ROOT, "output"))
os.makedirs(WORK, exist_ok=True)


def read_tsv(path):
    """Read a challenge TSV exactly as strings (no quoting, no NA conversion)."""
    tbl = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=1 << 26),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(strings_can_be_null=False, quoted_strings_can_be_null=False, null_values=[]),
    )
    return tbl.cast(pa.schema([(c, pa.string()) for c in tbl.column_names]))


def raw_table(split, name):
    """split in {train,test}; name in {source1,source2,source3,ground_truth}. Cached as parquet in WORK/raw."""
    cache = os.path.join(WORK, "raw", f"{split}_{name}.parquet")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        pq.write_table(read_tsv(os.path.join(DATA, split, f"{split}_{name}.tsv")), cache, compression="zstd")
    return pq.read_table(cache)


def gt_pairs():
    """Ground truth as a dict: S2/S3 id -> S1 id (it is a strict partition)."""
    gt = raw_table("train", "ground_truth").to_pydict()
    lab = {}
    for a, l in zip(gt["source1_entity_id"], gt["matched_entity_ids"]):
        if l:
            for i in l.split(","):
                if i:
                    lab[i] = a
    return lab


import numpy as np
import pyarrow.compute as pc


def id_to_int(arr):
    """'S2-681193310' -> 2*10^10 + 681193310 (int64). Works on pyarrow string arrays."""
    src = pc.cast(pc.utf8_slice_codeunits(arr, 1, 2), pa.int64())
    num = pc.cast(pc.utf8_slice_codeunits(arr, 3), pa.int64())
    return pc.add(pc.multiply(src, 10_000_000_000), num).to_numpy(zero_copy_only=False)


def int_to_id(x):
    """Convert our int64 id back to the official string id (e.g. 20187020300 -> 'S2-187020300')."""
    x = int(x)
    return f"S{x // 10_000_000_000}-{x % 10_000_000_000}"


def gt_arrays():
    """Ground truth as two aligned int64 arrays sorted by record id: (rec_ids, s1_ids)."""
    gt = raw_table("train", "ground_truth")
    lists = pc.split_pattern(gt["matched_entity_ids"], ",")
    flat, parent = pc.list_flatten(lists), pc.list_parent_indices(lists)
    mask = pc.not_equal(flat, "")
    rec = id_to_int(flat.filter(mask))
    s1 = id_to_int(pc.take(gt["source1_entity_id"], parent.filter(mask)))
    o = np.argsort(rec)
    return rec[o], s1[o]


def lookup(sorted_keys, values, query, missing=-1):
    """Vectorised dict lookup on sorted int64 keys."""
    pos = np.searchsorted(sorted_keys, query)
    pos = np.clip(pos, 0, len(sorted_keys) - 1)
    hit = sorted_keys[pos] == query
    return np.where(hit, values[pos], missing)
