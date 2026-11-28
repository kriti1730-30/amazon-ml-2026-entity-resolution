"""Label-free address-alias mining on any split (used for TEST, incl. unseen France).

Pseudo-pairs = each record's rank-0 blocking candidate when it is near-certain (high blocking score, identical
first house number, identical core name). On those we run the same component-difference alias learner as
learn_dicts.py (which uses train labels) and patch the normalized address fields of that split's S2/S3 records
(e.g. 'gironde' -> 'nouvelle aquitaine', 'nord' -> 'hauts de france' are discovered automatically).
"""
import os, sys, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import WORK
from dataset import load_cands, fetch_fields


def mine(split, country, min_count=30, purity=0.5, min_score=0.6):
    """Mine address aliases on TEST without labels: address words that consistently replace each other
    between confident same-name, same-number pairs.
    """
    c = load_cands(split, country, 1)
    c = c[c.score >= min_score]
    a = fetch_fields(split, country, c.s1.to_numpy(), ["source1"], ["core", "addr", "nums"])
    b = fetch_fields(split, country, c.rec.to_numpy(), ["source2", "source3"], ["core", "addr", "nums"])
    alias, seen = defaultdict(Counter), Counter()
    n = 0
    for ac, aa, an, bc, ba, bn in zip(a["core"], a["addr"], a["nums"], b["core"], b["addr"], b["nums"]):
        if not ba or ac != bc or not an or an.split()[0] != (bn.split() or [""])[0]:
            continue
        n += 1
        ca, cb = set(aa.split(" , ")), set(ba.split(" , "))
        for x in cb:
            seen[x] += 1
        d1, d2 = cb - ca, ca - cb
        if 1 <= len(d1) <= 3 and 1 <= len(d2) <= 3:
            for x in d1:
                for y in d2:
                    alias[x][y] += 1
    # guard: a component that clean S1 itself uses is a canonical form (e.g. 'washington' in 'washington , dc'),
    # never rewrite it
    s1 = pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["country", "addr"])
    s1 = s1.filter(pc.equal(s1["country"], country))
    s1_comp = Counter(x for a in s1["addr"].to_pylist() for x in set(a.split(" , ")))
    out = {}
    for x, cnt in alias.items():
        y, k = cnt.most_common(1)[0]
        if k >= min_count and k / seen[x] >= purity and not any(ch.isdigit() for ch in x) and s1_comp[x] < 20:
            out[x] = y
    print(f"[{split}/{country}] pseudo-pairs {n:,} -> {len(out)} aliases; e.g. {list(out.items())[:12]}", flush=True)
    return out


def patch(split, aliases_by_country):
    """Rewrite the normalised S2/S3 addresses with the mined aliases."""
    for src in ["source2", "source3"]:
        p = os.path.join(WORK, "norm", f"{split}_{src}.parquet")
        t = pq.read_table(p)
        country = t["country"].to_pylist(); addr = t["addr"].to_pylist()
        new = []
        changed = 0
        for c, a in zip(country, addr):
            al = aliases_by_country.get(c)
            if al and a:
                comps = a.split(" , ")
                m = [al.get(x, x) for x in comps]
                if m != comps:
                    changed += 1
                    a = " , ".join(m)
            new.append(a)
        t = t.set_column(t.schema.get_field_index("addr"), "addr", pa.array(new, pa.string()))
        pq.write_table(t, p, compression="zstd")
        print(f"patched {src}: {changed:,} addresses changed", flush=True)


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    countries = sorted(set(pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["country"])["country"].to_pylist()))
    al = {c: mine(split, c) for c in countries}
    json.dump(al, open(os.path.join(WORK, f"self_aliases_{split}.json"), "w"), indent=0)
    patch(split, al)
