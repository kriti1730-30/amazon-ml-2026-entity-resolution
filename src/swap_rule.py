"""Word-substitution sibling filter (label-free, learned per split and country from the candidate graph).

Generator fact (verified on labelled train): when a record sits at the S1's exact house number and its name equals
the S1 name with ONE word dropped and ONE word added, it is a true copy only if the added
word belongs to a small closed set of noise suffixes (US: center/services/service/partners; France: fils/cie/groupe/
services/developpement/associes/france). Any other added word is a word-substitution sibling (P(true) ~ 0).

The benign set is found WITHOUT labels: noise suffixes occur mostly at the S1's exact number, sibling words mostly at
sibling-shifted numbers. exact_share = exact / (exact + shifted) separates them (train: 0.86-0.89 vs 0.01-0.35).
Accepted matches in the pattern whose added word is a confident sibling word are dropped (precision first).
Typos / transliterations of the dropped word (fuzzy ratio >= 80 or same phonetic skeleton) are never treated as swaps.
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from dataset import load_cands, rank0_edges, record_keys
from features import FieldStore, SIB_DELTAS
from normalize import skeleton


def _swap(a_core, b_core):
    """-> added word if record = S1 name with exactly 1 word dropped and 1 word added (not a typo of the dropped).
    (Pure additions are a different generator pattern - qualifier siblings - and are left to the model.)"""
    X, Y = set(a_core.split()), set(b_core.split())
    add, drop = Y - X, X - Y
    if len(add) != 1 or len(drop) != 1:
        return None
    w, d = next(iter(add)), next(iter(drop))
    if fuzz.ratio(w, d) >= 80 or skeleton(w) == skeleton(d):
        return None
    return w


def learn_stats(split, country):
    """word -> (n_exact, n_shifted) over best-candidate edges in the swap pattern."""
    e = rank0_edges(load_cands(split, country, 1))
    rk = record_keys(split, country, ["source2", "source3"]).set_index("id")
    sk = record_keys(split, country, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(e.rec).to_numpy(); fa = sk.fnum.reindex(e.s1).to_numpy()
    ok = (fb >= 0) & (fa >= 0)
    kind = np.where(ok & (fb == fa), 1, np.where(ok & np.isin(fb - fa, list(SIB_DELTAS)), 2, 0))
    e = e[kind > 0]; kind = kind[kind > 0]
    a = FieldStore(split, ("source1",), country).get(e.s1.to_numpy(), ["core"])["core"]
    b = FieldStore(split, ("source2", "source3"), country).get(e.rec.to_numpy(), ["core"])["core"]
    words = [_swap(x, y) for x, y in zip(a, b)]
    df = pd.DataFrame({"w": words, "k": kind}).dropna()
    g = df.groupby(["w", "k"]).size().unstack(fill_value=0).reindex(columns=[1, 2], fill_value=0)
    return {w: (int(r[1]), int(r[2])) for w, r in g.iterrows()}


def sibling_words(stats, min_n=30, max_share=0.6):
    """Words that appear almost only at shifted house numbers, i.e. sibling markers."""
    return {w for w, (ex, sh) in stats.items() if ex + sh >= min_n and ex / (ex + sh) <= max_share}


def filter_matches(split, country, ms1, mrec, sib_words):
    """Drop accepted (s1, rec) matches at the exact number whose added word is a sibling word. Returns keep mask."""
    if len(ms1) == 0:
        return np.zeros(0, bool)
    rk = record_keys(split, country, ["source2", "source3"]).set_index("id")
    sk = record_keys(split, country, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(mrec).to_numpy(); fa = sk.fnum.reindex(ms1).to_numpy()
    exact = (fb >= 0) & (fa >= 0) & (fb == fa)
    keep = np.ones(len(ms1), bool)
    idx = np.flatnonzero(exact)
    a = FieldStore(split, ("source1",), country).get(np.asarray(ms1)[idx], ["core"])["core"]
    b = FieldStore(split, ("source2", "source3"), country).get(np.asarray(mrec)[idx], ["core"])["core"]
    for i, x, y in zip(idx, a, b):
        w = _swap(x, y)
        if w is not None and w in sib_words:
            keep[i] = False
    return keep
