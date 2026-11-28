"""Learned log-odds of name-token differences (sibling-qualifier detector).

For a candidate pair, 'extra' tokens are name tokens of the record with no fuzzy partner in the S1 name,
'missing' tokens the reverse. From labelled training pairs we estimate, per token t,
    llr(+t) = log[(pos_t + 1) / (neg_t + 1)] - log[(P + 1) / (N + 1)]
i.e. how much seeing t as an extra word shifts the match odds relative to the base rate. Words that the
generator adds to create siblings (holdings, west, uptown ...) get strongly negative values; benign noise words
(services, center ...) stay near zero. Cross-fitted on training data to avoid target leakage.
"""
from collections import Counter
import numpy as np
from features import _tok_diff


def diffs_chunk(args):
    """-> per pair (extra name tokens, missing name tokens, extra legal tokens, missing legal tokens)."""
    a_core, b_core, a_leg, b_leg = args
    out = []
    for x, y, la, lb in zip(a_core, b_core, a_leg, b_leg):
        A, B = set(x.split()), set(y.split())
        LA, LB = set(la.split()), set(lb.split())
        ex, mi = (_tok_diff(A, B), _tok_diff(B, A)) if y else ([], [])
        out.append((ex, mi, list(LB - LA), list(LA - LB)))
    return out


def compute_diffs(a_core, b_core, a_leg, b_leg, pool, chunk=50_000):
    """Name words and legal forms added / removed between S1 and record, for every pair (parallel)."""
    jobs = [(a_core[i:i + chunk], b_core[i:i + chunk], a_leg[i:i + chunk], b_leg[i:i + chunk]) for i in range(0, len(a_core), chunk)]
    res = []
    for r in pool.map(diffs_chunk, jobs):
        res.extend(r)
    return res


def fit_llr(diffs, y, min_count=20):
    """Smoothed log-likelihood ratio of each added/removed word: noise words vs sibling words."""
    pos, neg = Counter(), Counter()
    for (ex, mi, lex, lmi), lab in zip(diffs, y):
        c = pos if lab else neg
        c.update("+" + t for t in set(ex)); c.update("-" + t for t in set(mi))
        c.update("L+" + t for t in lex); c.update("L-" + t for t in lmi)
    P, N = int(np.sum(y)), int(len(y) - np.sum(y))
    base = np.log((P + 1) / (N + 1))
    out = {}
    for t in set(pos) | set(neg):
        if pos[t] + neg[t] >= min_count:
            out[t] = float(np.log((pos[t] + 1) / (neg[t] + 1)) - base)
    return out


def llr_features(diffs, llr):
    """-> (extra_llr_max, extra_llr_sum, missing_llr_max, legal_llr) arrays, same definitions as features.pair_row."""
    n = len(diffs)
    e_max, e_sum, m_max, l_llr = (np.zeros(n, np.float32) for _ in range(4))
    for i, (ex, mi, lex, lmi) in enumerate(diffs):
        el = [llr.get("+" + t, 0.0) for t in ex]; ml = [llr.get("-" + t, 0.0) for t in mi]
        e_max[i] = max(el) if el else 0.0; e_sum[i] = sum(el); m_max[i] = max(ml) if ml else 0.0
        l_llr[i] = sum(llr.get("L+" + t, 0.0) for t in lex) + sum(llr.get("L-" + t, 0.0) for t in lmi)
    return e_max, e_sum, m_max, l_llr
