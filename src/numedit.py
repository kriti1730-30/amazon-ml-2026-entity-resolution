"""House-number edit features (v7): how the record's first house number was derived from the S1's.

Why: the generator corrupts true copies' numbers (last digit dropped, digit typos) AND builds siblings by shifting the
number by a small offset - and a sibling whose number is then truncated (2311 -> 231) looks exactly like a truncated
true copy (2310 -> 231). Without explicit edit types the model sees both as an unexplained mismatch; on val, accepted
truncated-number pairs were the least precise category (US 98.3% vs 99.9% for exact numbers).

All features are vectorised over int64 arrays fa (S1) and fb (record), -1 = no number.
"""
import numpy as np
from features import SIB_DELTAS

NUMEDIT_COLS = ["ne_trunc", "ne_del", "ne_ins", "ne_sub", "ne_sub_pos", "ne_transp", "ne_last_a", "ne_ndig_diff",
                "ne_sib_trunc"]
_MAXD = 8


def _ndig(x):
    """Number of digits of each house number."""
    return np.where(x > 0, np.floor(np.log10(np.maximum(x, 1))).astype(np.int64) + 1, 1)


def _deletions(x, nd):
    """Every number obtained by deleting one digit of x -> list of arrays (-2 where not applicable)."""
    out = []
    for k in range(_MAXD):
        p = 10 ** k
        v = (x // (p * 10)) * p + x % p
        out.append(np.where((nd > k) & (nd >= 2), v, -2))
    return out


def numedit_features(fa, fb):
    """House-number edit types between S1 and record (truncated, deleted/inserted/substituted digit, ...),
    which separate typing noise from sibling shifts.
    """
    fa = np.asarray(fa, np.int64); fb = np.asarray(fb, np.int64)
    ok = (fa >= 0) & (fb >= 0)
    na, nb = _ndig(fa), _ndig(fb)
    trunc = ok & (fa >= 10) & (fb == fa // 10)
    dele = np.zeros(len(fa), bool); ins = np.zeros(len(fa), bool)
    for v in _deletions(fa, na):
        dele |= ok & (v == fb)
    for v in _deletions(fb, nb):
        ins |= ok & (v == fa)
    same_len = ok & (na == nb) & (fa != fb)
    ndiff = np.zeros(len(fa), np.int64); pos = np.full(len(fa), -1, np.int64)
    da_prev = db_prev = None; transp = np.zeros(len(fa), bool)
    for k in range(_MAXD):
        da = (fa // 10 ** k) % 10; db = (fb // 10 ** k) % 10
        d = same_len & (k < na) & (da != db)
        ndiff += d
        pos = np.where(d & (pos < 0), k, pos)
        if da_prev is not None:
            transp |= same_len & (k < na) & (da == db_prev) & (db == da_prev) & (da != db)
        da_prev, db_prev = da, db
    sub = same_len & (ndiff == 1)
    transp &= ndiff == 2
    sib_trunc = np.zeros(len(fa), bool)
    for d in SIB_DELTAS:
        sib_trunc |= ok & (fa >= 10) & ((fa + d) // 10 == fb)
    sib_trunc &= ~trunc
    return {
        "ne_trunc": trunc.astype(np.float32),
        "ne_del": (dele & ~trunc).astype(np.float32),
        "ne_ins": ins.astype(np.float32),
        "ne_sub": sub.astype(np.float32),
        "ne_sub_pos": np.where(sub, pos, -1).astype(np.float32),
        "ne_transp": transp.astype(np.float32),
        "ne_last_a": np.where(fa >= 0, fa % 10, -1).astype(np.float32),
        "ne_ndig_diff": np.where(ok, nb - na, -9).astype(np.float32),
        "ne_sib_trunc": sib_trunc.astype(np.float32),
    }


if __name__ == "__main__":
    fa = np.array([2310, 2311, 1990, 156, 3416, 413, 4017, 22, 45, 100, -1, 7])
    fb = np.array([231, 231, 990, 16, 3146, 414, 403, 202, 45, 10, 5, 7])
    f = numedit_features(fa, fb)
    for i in range(len(fa)):
        print(fa[i], fb[i], {k: float(v[i]) for k, v in f.items() if v[i] not in (0, -1, -9)})
