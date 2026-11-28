"""Candidate generation (blocking).

For each S2/S3 record we retrieve its top-K most similar S1 entities *within the same country* using a hashed,
IDF-weighted sparse token representation (cosine similarity via chunked sparse matrix products).

Token families (typed so they never collide semantically):
  n:  name core token                 p:  4-char prefix of name token (typo robust)
  w:  6-char prefix of web stem / of concatenated core name (links 'feisequity.com' to 'Feis Equity ...')
  a:  rare address word               #:  address number
  x:  number x address word composite (very specific: '1795_westchester')
  y:  first name token x first number composite
IDF is computed from S1 of the same country; tokens with very high S1 document frequency are pruned
(block purging), which bounds the cost of the sparse product.
"""
import time, zlib
import numpy as np
import scipy.sparse as sp

NBITS = 24
NB = 1 << NBITS
GENERIC_ADDR = {"st", "ave", "rd", "dr", "ct", "ln", "blvd", "hwy", "pkwy", "pl", "cir", "trl", "ter", "sq", "xing",
                "ste", "apt", "bldg", "fl", "unit", "n", "s", "e", "w", "ne", "nw", "se", "sw", "nr", "opp", "no",
                "way", "the", "and", "of", "de", "du", "des", "la", "le", "rue", "floor", "shop", "flat", "plot", "h",
                "pmb", "box", "po", "road", "near"}


from collections import Counter

LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "4": "a", "6": "g", "7": "t", "8": "b"})
INF = 1 << 30
# word document-frequency tables (from S1 of the current country); set by set_rarity()
_NDF, _ADF, _NUMDF = {}, {}, {}


def _addr_words(addr):
    """Informative address words: 3+ letters, not a number, not a generic word like 'st' or 'road'."""
    return [w for w in addr.replace(",", " ").split() if len(w) >= 3 and not w.isdigit() and w not in GENERIC_ADDR]


def set_rarity(fields):
    """Compute S1 document frequencies so that every record picks its keys by rarity (order-invariant)."""
    global _NDF, _ADF, _NUMDF
    nd, ad, nu = Counter(), Counter(), Counter()
    for c, a, ad_, n in zip(fields["core"], fields["alt"], fields["addr"], fields["nums"]):
        nd.update(set(c.split() + a.split())); ad.update(set(_addr_words(ad_))); nu.update(set(n.split()))
    _NDF, _ADF, _NUMDF = dict(nd), dict(ad), dict(nu)


def _rare(tokens, df, k):
    """k rarest distinct tokens known to S1 (unknown tokens can never match S1 -> ranked last)."""
    u = list(dict.fromkeys(tokens))
    u.sort(key=lambda t: df.get(t, INF))
    return u[:k]


# key budgets: the S1 (index) side expands more words/numbers than the query side (asymmetric blocking)
LIMITS = {"rec": dict(n=3, alt=2, num=3, w=5, nw=4, na_n=2, na_w=3, aa=4),
          "s1": dict(n=4, alt=2, num=3, w=9, nw=6, na_n=3, na_w=9, aa=6)}


def record_tokens(core, alt, web, addr, nums, side="rec"):
    """Composite blocking keys chosen by rarity. Each key is specific; 4-char prefixes add typo robustness."""
    L = LIMITS[side]
    toks = []
    ct = [t for t in core.split() if len(t) >= 2]
    nt = _rare(ct, _NDF, L["n"])
    at = _rare([t for t in alt.split() if len(t) >= 2], _NDF, L["alt"])
    names = [t[:4] for t in nt + at]
    nl = _rare(nums.split(), _NUMDF, L["num"])
    words = _rare(_addr_words(addr), _ADF, L["w"])
    stem = web.translate(LEET)[:6] if web else ("".join(ct)[:6] if ct else "")
    for t in nt + at:
        toks.append("n:" + t)
    if len(ct) >= 2:
        toks.append("nf:" + " ".join(ct))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x, y = sorted((names[i], names[j]))
            toks.append("nn:" + x + "_" + y)
    for n in nl:
        toks.append("#:" + n)
        for t in names[:3]:
            toks.append("n#:" + t + "_" + n)
        if stem:
            toks.append("w#:" + stem + "_" + n)
        for w in words[:L["nw"]]:
            toks.append("x:" + n + "_" + w)
    for w in words[:L["na_w"]]:
        toks.append("a:" + w)
        for t in names[:L["na_n"]]:
            toks.append("na:" + t + "_" + w)
        if stem:
            toks.append("wa:" + stem + "_" + w)
    k = min(len(words), L["aa"])
    for i in range(k):
        for j in range(i + 1, k):
            x, y = sorted((words[i], words[j]))
            toks.append("aa:" + x + "_" + y)
    return toks


def hash_fields(core, alt, web, addr, nums, side="rec"):
    """Stream token generation + crc32 hashing (never materialises token strings for millions of rows)."""
    lens = []

    def gen():
        """Stream the hashed blocking keys record by record (keeps memory low)."""
        for c, a, w, ad, n in zip(core, alt, web, addr, nums):
            toks = record_tokens(c, a, w, ad, n, side)
            lens.append(len(toks))
            for t in toks:
                yield zlib.crc32(t.encode()) & (NB - 1)

    idx = np.fromiter(gen(), dtype=np.int32)
    indptr = np.zeros(len(lens) + 1, dtype=np.int64); np.cumsum(lens, out=indptr[1:])
    return indptr, idx


def build_matrix(indptr, idx, idf):
    """Build the L2-normalised, IDF-weighted sparse key matrix (one row per record)."""
    m = sp.csr_matrix((np.ones(len(idx), np.float32), idx.copy(), indptr.copy()), shape=(len(indptr) - 1, NB))
    m.sum_duplicates()
    m.data = idf[m.indices]
    m.eliminate_zeros()
    norms = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()) + 1e-9
    m = sp.diags(1 / norms).dot(m).tocsr().astype(np.float32)
    return m


def topk_sparse(A, BT, k, chunk=4000):
    """For each row of A, top-k columns of A @ BT. Returns (cols [n,k] int32 (-1 pad), scores [n,k] f32)."""
    n = A.shape[0]
    cols = np.full((n, k), -1, np.int32); sc = np.zeros((n, k), np.float32)
    for s in range(0, n, chunk):
        C = (A[s:s + chunk] @ BT).tocsr()
        if C.nnz == 0:
            continue
        rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
        # single float key: row-major, descending score within row (much faster than lexsort)
        order = np.argsort(rows * 4.0 + (2.0 - C.data.astype(np.float64)))
        r_sorted = rows[order]
        rank = np.arange(len(order)) - C.indptr[r_sorted]
        keep = rank < k
        o = order[keep]; rr = r_sorted[keep]; kk = rank[keep]
        cols[s + rr, kk] = C.indices[o]; sc[s + rr, kk] = C.data[o]
    return cols, sc


def s1_index(fields, max_df=300):
    """fields: dict of lists for S1 (core, alt, web, addr, nums). Returns (BT, idf). Also sets rarity tables."""
    set_rarity(fields)
    ip1, ix1 = hash_fields(fields["core"], fields["alt"], fields["web"], fields["addr"], fields["nums"], side="s1")
    # NB: pass copies - scipy does not copy and sum_duplicates() would dedupe ix1 in place (row drift bug)
    m1 = sp.csr_matrix((np.ones(len(ix1), np.float32), ix1.copy(), ip1.copy()), shape=(len(ip1) - 1, NB)); m1.sum_duplicates()
    df = np.bincount(m1.indices, minlength=NB)
    del m1
    idf = np.log((len(ip1) + 1) / (df + 1)).astype(np.float32) + 1.0
    idf[(df == 0) | (df > max_df)] = 0.0
    B = build_matrix(ip1, ix1, idf)
    return B.T.tocsr(), idf


def query(BT, idf, fields, k):
    """Top-k most similar S1 entities for every query record (cosine on the hashed keys)."""
    ip, ix = hash_fields(fields["core"], fields["alt"], fields["web"], fields["addr"], fields["nums"])
    return topk_sparse(build_matrix(ip, ix, idf), BT, k)
