"""Pairwise features for (S1 entity a, S2/S3 record b) candidate pairs + candidate-graph context features.

Everything is country-agnostic (no country one-hot); France is handled by the same code path.
"""
import math
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

from common import WORK
from normalize import skeleton

SIB_DELTAS = {1, 2, 3, 4, 5, 7, 9, 11, 13, 21}  # house-number offsets used by the sibling generator (EDA on train)
FIELDS = ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"]

PAIR_COLS = [
    # names
    "n_ratio", "n_tsort", "n_tset", "n_partial", "n_jw", "n_jacc", "n_len_a", "n_len_b", "n_extra", "n_missing",
    "n_extra_llr_max", "n_extra_llr_sum", "n_missing_llr_max", "n_first_eq", "n_skel", "n_core_eq",
    "l_eq", "l_a_empty", "l_b_empty", "l_conflict", "w_is_web", "w_score", "w_prefix", "alt_tset",
    "f_native", "f_unk_native", "f_leet", "f_idtag", "f_honor", "f_alt",
    # addresses
    "a_b_empty", "a_null", "a_ratio", "a_tsort", "a_tset", "a_partial", "a_comp_jacc", "a_word_jacc",
    "a_word_extra", "a_word_missing",
    # numbers
    "num_n_a", "num_n_b", "num_jacc", "num_common", "num_a_sub_b", "num_b_sub_a", "num_first_eq",
    "num_first_delta", "num_first_sib", "num_first_lev", "num_first_trunc", "num_min_delta", "num_any_sib",
    # v2: number substitution, legal diff, name rarity (IDF)
    "num_missing", "num_extra", "num_sub_any", "num_sub_sib", "num_last_eq", "num_last_delta",
    "l_missing", "l_extra", "l_llr",
    "n_idf_cov_a", "n_idf_cov_b", "n_idf_extra", "n_mindf_a", "n_idf_sum_a",
]

_LLR = {}
_NDF = {}
_NS1 = 1


def _init(llr, ndf=None, n_s1=1):
    """llr: learned token log-odds; ndf: S1 document frequency of name tokens (country of the pairs)."""
    global _LLR, _NDF, _NS1
    _LLR = llr or {}
    _NDF = ndf or {}
    _NS1 = max(n_s1, 1)


def _idf(t):
    """Inverse document frequency of a name token among the country's S1 names."""
    return math.log(_NS1 / (1 + _NDF.get(t, 0)))


def _fuzzy_in(t, S):
    """True if token t is in S exactly or with fuzzy ratio >= 80 (typo tolerant)."""
    return t in S or any(fuzz.ratio(t, x) >= 80 for x in S)


def _tok_diff(A, B):
    """tokens of B with no fuzzy (>=80) partner in A."""
    out = []
    for t in B:
        if t in A:
            continue
        if any(fuzz.ratio(t, s) >= 80 for s in A):
            continue
        out.append(t)
    return out


def _int(s):
    """Leading digits of a house-number string as an int (None if not a number)."""
    try:
        return int(s[:9])
    except Exception:
        return None


def pair_row(a_core, a_legal, a_addr, a_nums, b_core, b_legal, b_alt, b_web, b_addr, b_nums, b_nflags, b_aflags):
    """All pairwise features of one (S1, record) pair: name, legal form, word log-odds, web handle,
    address and house-number relations (order = PAIR_COLS).
    """
    llr = _LLR
    r = []
    A = a_core.split(); B = b_core.split(); As, Bs = set(A), set(B)
    if b_core:
        r += [fuzz.ratio(a_core, b_core) / 100, fuzz.token_sort_ratio(a_core, b_core) / 100,
              fuzz.token_set_ratio(a_core, b_core) / 100, fuzz.partial_ratio(a_core, b_core) / 100,
              JaroWinkler.similarity(a_core, b_core), len(As & Bs) / max(len(As | Bs), 1)]
    else:
        r += [-1, -1, -1, -1, -1, -1]
    extra = _tok_diff(As, Bs) if b_core else []
    missing = _tok_diff(Bs, As) if b_core else []
    el = [llr.get("+" + t, 0.0) for t in extra]; ml = [llr.get("-" + t, 0.0) for t in missing]
    r += [len(A), len(B), len(extra), len(missing), max(el) if el else 0.0, sum(el), max(ml) if ml else 0.0,
          float(bool(A) and bool(B) and A[0] == B[0])]
    r.append(fuzz.ratio(" ".join(skeleton(t) for t in A), " ".join(skeleton(t) for t in B)) / 100 if b_core else -1)
    r.append(float(As == Bs and bool(As)))
    la, lb = set(a_legal.split()), set(b_legal.split())
    r += [float(la == lb), float(not la), float(not lb), float(bool(la) and bool(lb) and not (la & lb))]
    lmiss, lext = la - lb, lb - la
    v2_legal = [len(lmiss), len(lext), sum(llr.get("L-" + t, 0.0) for t in lmiss) + sum(llr.get("L+" + t, 0.0) for t in lext)]
    if As:
        ia = {t: _idf(t) for t in As}
        tot = sum(ia.values()) or 1.0
        cov_a = sum(v for t, v in ia.items() if _fuzzy_in(t, Bs)) / tot
        ib = [_idf(t) for t in Bs]
        cov_b = (sum(_idf(t) for t in Bs if _fuzzy_in(t, As)) / (sum(ib) or 1.0)) if Bs else -1
        v2_name = [cov_a, cov_b, sum(_idf(t) for t in extra), math.log1p(min(_NDF.get(t, 0) for t in As)), tot]
    else:
        v2_name = [-1, -1, -1, -1, 0]
    if b_web:
        cc = "".join(A)
        r += [1.0, max(fuzz.partial_ratio(b_web, cc), fuzz.ratio(b_web, cc[:len(b_web)])) / 100]
        k = 0
        while k < min(len(b_web), len(cc)) and b_web[k] == cc[k]:
            k += 1
        r.append(k / max(len(b_web), 1))
    else:
        r += [0.0, -1, -1]
    r.append(fuzz.token_set_ratio(a_core, b_alt) / 100 if b_alt else -1)
    f = b_nflags
    r += [float(f & 1 > 0), float(f & 64 > 0), float(f & 32 > 0), float(f & 8 > 0), float(f & 16 > 0), float(f & 4 > 0)]
    # ---------------- address
    empty = (b_aflags & 1) > 0 or not b_addr
    r += [float(empty), float(b_aflags & 2 > 0)]
    if not empty and a_addr:
        a1, b1 = a_addr.replace(" , ", " "), b_addr.replace(" , ", " ")
        r += [fuzz.ratio(a1, b1) / 100, fuzz.token_sort_ratio(a1, b1) / 100, fuzz.token_set_ratio(a1, b1) / 100,
              fuzz.partial_ratio(a1, b1) / 100]
        ca, cb = set(a_addr.split(" , ")), set(b_addr.split(" , "))
        r.append(len(ca & cb) / max(len(ca | cb), 1))
        wa = {w for w in a1.split() if not w.isdigit()}; wb = {w for w in b1.split() if not w.isdigit()}
        r += [len(wa & wb) / max(len(wa | wb), 1), len(wb - wa), len(wa - wb)]
    else:
        r += [-1] * 8
    # ---------------- numbers
    na, nb = a_nums.split(), b_nums.split()
    sa, sb = set(na), set(nb)
    r += [len(sa), len(sb)]
    if sa and sb:
        r += [len(sa & sb) / len(sa | sb), len(sa & sb), float(sa <= sb), float(sb <= sa), float(na[0] == nb[0])]
        x, y = _int(na[0]), _int(nb[0])
        d = (y - x) if (x is not None and y is not None) else 0
        r += [max(-1000, min(1000, d)), float(d in SIB_DELTAS), Levenshtein.distance(na[0], nb[0]),
              float(na[0] != nb[0] and (na[0].startswith(nb[0]) or na[0].endswith(nb[0]) or nb[0].startswith(na[0])))]
        md, anys = 10 ** 6, 0.0
        for u in sa:
            iu = _int(u)
            for v in sb:
                iv = _int(v)
                if iu is None or iv is None or iu == iv:
                    continue
                dd = iv - iu
                md = min(md, abs(dd))
                if dd in SIB_DELTAS:
                    anys = 1.0
        r += [min(md, 1000), anys]
        ca_, cb_ = Counter(na), Counter(nb)          # multiset: '1st fl ... 53/1' keeps both 1s
        miss, ext = set(ca_ - cb_), set(cb_ - ca_)
        sub_any = float(bool(miss) and bool(ext)); sub_sib = 0.0
        for u in miss:
            iu = _int(u)
            for v in ext:
                iv = _int(v)
                if iu is not None and iv is not None and (iv - iu) in SIB_DELTAS:
                    sub_sib = 1.0
        xl, yl = _int(na[-1]), _int(nb[-1])
        ld = (yl - xl) if (xl is not None and yl is not None) else 0
        v2_num = [len(miss), len(ext), sub_any, sub_sib, float(na[-1] == nb[-1]), max(-1000, min(1000, ld))]
    else:
        r += [-1, 0, -1, -1, -1, 0, 0, -1, -1, -1, 0]
        v2_num = [len(sa), len(sb), 0, 0, -1, 0]
    return r + v2_num + v2_legal + v2_name


def _chunk(args):
    """Worker job: feature rows for one chunk of pairs."""
    return np.asarray([pair_row(*x) for x in zip(*args)], dtype=np.float32)


def pair_features(a: dict, b: dict, pool=None, llr=None, chunk=50_000):
    """a, b: dicts of equal-length lists (a: core, legal, addr, nums; b: core, legal, alt, web, addr, nums, nflags, aflags)."""
    cols = [a["core"], a["legal"], a["addr"], a["nums"], b["core"], b["legal"], b["alt"], b["web"], b["addr"],
            b["nums"], b["nflags"], b["aflags"]]
    n = len(cols[0])
    jobs = [[c[i:i + chunk] for c in cols] for i in range(0, n, chunk)]
    if pool is None:
        if llr is not None:          # only (re)initialise when explicitly given; never wipe tables set by _init()
            _init(llr, _NDF, _NS1)
        parts = [_chunk(j) for j in jobs]
    else:
        parts = pool.map(_chunk, jobs)
    return np.vstack(parts) if parts else np.zeros((0, len(PAIR_COLS)), np.float32)


# ------------------------------------------------------------------------------------------------------------
# Field lookup by id
# ------------------------------------------------------------------------------------------------------------
class FieldStore:
    """Holds normalized fields for one split (S1 + S2 + S3) as Arrow, fetches rows by int64 id."""

    def __init__(self, split, sources=("source1", "source2", "source3"), country=None):
        """Load the normalised tables of the given sources and sort them by id for fast lookups."""
        tbls = []
        for s in sources:
            t = pq.read_table(os.path.join(WORK, "norm", f"{split}_{s}.parquet"))
            if country:
                t = t.filter(pc.equal(t["country"], country))
            tbls.append(t)
        t = pa.concat_tables(tbls)
        ids = t["id"].to_numpy()
        o = np.argsort(ids)
        self.ids = ids[o]
        self.t = t.take(pa.array(o))

    def get(self, ids, fields=FIELDS):
        """Fetch the requested normalised fields for a list of ids (same order)."""
        pos = np.searchsorted(self.ids, ids)
        pos = np.clip(pos, 0, len(self.ids) - 1)
        assert (self.ids[pos] == ids).all(), "unknown id"
        sub = self.t.take(pa.array(pos))
        return {f: sub[f].to_pylist() for f in fields}
