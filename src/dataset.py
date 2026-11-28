"""Candidate tables -> context (graph) features -> pairwise features.

Context features are label-free statistics of the candidate graph, computed identically for train and test:
  score, rank, margin to the best competing S1 of the same record, number of close competitors,
  and "corroboration": how many OTHER records chose the same S1 as their best candidate, and how many of those
  share this record's first house number / core name. True entities have ~3.5 mutually consistent copies,
  sibling distractors are lone records with a shifted number.
"""
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import WORK

CTX_COLS = ["score", "rank", "margin", "top1", "top2", "n_close", "is_s3",
            "s1_n0", "sup_total", "sup_num", "sup_core", "s1_selfnum_n0", "b_fnum_is_s1num",
            "s1_name_cnt", "s1_addr_cnt", "rec_same_name_cands"]


def load_cands(split, country, K):
    """Load one country's blocking candidates (rec, s1, score, rank), top-K ranks only."""
    parts = []
    for src in ["source2", "source3"]:
        f = os.path.join(WORK, "cands", f"{split}_{country}_{src}.parquet")
        parts.append(pq.read_table(f, filters=[("rank", "<", K)]))
    t = pa.concat_tables(parts)
    return pd.DataFrame({"rec": t["rec"].to_numpy(), "s1": t["s1"].to_numpy(),
                         "score": t["score"].to_numpy(), "rank": t["rank"].to_numpy().astype(np.int8)})


def record_keys(split, country, sources):
    """id -> first house number (int64, -1 if none) and hash of the core name, for the given sources."""
    out = []
    for s in sources:
        t = pq.read_table(os.path.join(WORK, "norm", f"{split}_{s}.parquet"), columns=["id", "country", "core", "nums", "addr"])
        t = t.filter(pc.equal(t["country"], country))
        fn = pc.struct_field(pc.extract_regex(t["nums"], r"^(?P<n>\d{1,15})"), [0])
        fn = pc.fill_null(pc.cast(fn, pa.int64()), -1).to_numpy()
        ch = pd.util.hash_array(t["core"].to_numpy(zero_copy_only=False)).astype(np.int64)
        ah = pd.util.hash_array(t["addr"].to_numpy(zero_copy_only=False)).astype(np.int64)
        out.append(pd.DataFrame({"id": t["id"].to_numpy(), "fnum": fn, "chash": ch, "ahash": ah}))
    return pd.concat(out, ignore_index=True)


def rank0_edges(c):
    """(rec, s1) of every record's best blocking candidate."""
    r0 = c["rank"].to_numpy() == 0
    return pd.DataFrame({"rec": c["rec"].to_numpy()[r0], "s1": c["s1"].to_numpy()[r0]})


def add_context(c, split, country, edges=None, rkeys=None, skeys=None):
    """c: candidate DataFrame (contiguous rows per record, ordered by rank). Adds CTX_COLS in place.
    edges: rank-0 edges of the FULL candidate table (defaults to those of c) used for corroboration counts."""
    rec = c["rec"].to_numpy(); sc = c["score"].to_numpy(); rk = c["rank"].to_numpy()
    starts = np.flatnonzero(rk == 0)
    assert (np.diff(starts) > 0).all()
    lens = np.diff(np.append(starts, len(c)))
    top1 = sc[starts]
    top2 = np.where(lens > 1, sc[np.minimum(starts + 1, len(c) - 1)], 0.0)
    c["top1"] = np.repeat(top1, lens); c["top2"] = np.repeat(top2, lens)
    c["margin"] = np.where(rk == 0, sc - c["top2"].to_numpy(), sc - c["top1"].to_numpy())
    close = (sc >= 0.8 * c["top1"].to_numpy()).astype(np.int32)
    c["n_close"] = np.repeat(np.add.reduceat(close, starts), lens)
    c["is_s3"] = (rec // 10_000_000_000 == 3).astype(np.int8)
    # corroboration on rank-0 edges
    if rkeys is None:
        rkeys = record_keys(split, country, ["source2", "source3"]).set_index("id")
    if skeys is None:
        skeys = record_keys(split, country, ["source1"]).set_index("id")
    if edges is None:
        edges = rank0_edges(c)
    b_fnum = rkeys["fnum"].reindex(rec).to_numpy(); b_ch = rkeys["chash"].reindex(rec).to_numpy()
    e0 = pd.DataFrame({"s1": edges["s1"].to_numpy(), "fnum": rkeys["fnum"].reindex(edges["rec"].to_numpy()).to_numpy(),
                       "chash": rkeys["chash"].reindex(edges["rec"].to_numpy()).to_numpy()})
    n0 = e0.groupby("s1").size()
    nnum = e0[e0.fnum >= 0].groupby(["s1", "fnum"]).size()
    ncore = e0.groupby(["s1", "chash"]).size()
    s1v = c["s1"].to_numpy()
    self0 = (rk == 0).astype(np.int32)
    c["s1_n0"] = n0.reindex(s1v).fillna(0).to_numpy()
    c["sup_total"] = c["s1_n0"].to_numpy() - self0
    idx = pd.MultiIndex.from_arrays([s1v, b_fnum])
    c["sup_num"] = np.where(b_fnum >= 0, nnum.reindex(idx).fillna(0).to_numpy() - self0, -1)
    c["sup_core"] = ncore.reindex(pd.MultiIndex.from_arrays([s1v, b_ch])).fillna(0).to_numpy() - self0
    s1_fnum = skeys["fnum"].reindex(s1v).to_numpy()
    c["s1_selfnum_n0"] = np.where(s1_fnum >= 0, nnum.reindex(pd.MultiIndex.from_arrays([s1v, s1_fnum])).fillna(0).to_numpy(), -1)
    c["b_fnum_is_s1num"] = np.where((b_fnum >= 0) & (s1_fnum >= 0), (b_fnum == s1_fnum).astype(np.int8), -1)
    # collisions: how many S1 share this S1's core name / exact address; how many of the record's candidates
    # carry the same S1 core name (generic names / co-located businesses are ambiguous)
    s1_ch = skeys["chash"].reindex(s1v).to_numpy(); s1_ah = skeys["ahash"].reindex(s1v).to_numpy()
    ncnt = skeys["chash"].value_counts(); acnt = skeys["ahash"].value_counts()
    c["s1_name_cnt"] = ncnt.reindex(s1_ch).fillna(0).to_numpy()
    c["s1_addr_cnt"] = acnt.reindex(s1_ah).fillna(0).to_numpy()
    same = pd.DataFrame({"rec": rec, "ch": s1_ch}).groupby(["rec", "ch"])["rec"].transform("size").to_numpy()
    c["rec_same_name_cands"] = same
    for col in CTX_COLS:
        if c[col].dtype == np.float64 or c[col].dtype == np.int64:
            c[col] = c[col].astype(np.float32)
    return c


def fetch_fields(split, country, ids, sources, fields):
    """Return {field: list} aligned with ids (int64), reading only the needed rows."""
    ids = np.asarray(ids)
    uniq = np.unique(ids)
    tabs = []
    for s in sources:
        t = pq.read_table(os.path.join(WORK, "norm", f"{split}_{s}.parquet"), columns=["id", "country"] + fields)
        t = t.filter(pc.is_in(t["id"], value_set=pa.array(uniq)))
        tabs.append(t)
    t = pa.concat_tables(tabs)
    tid = t["id"].to_numpy(); o = np.argsort(tid); tid = tid[o]
    pos = o[np.searchsorted(tid, ids)]
    sub = t.take(pa.array(pos))
    return {f: sub[f].to_pylist() for f in fields}
