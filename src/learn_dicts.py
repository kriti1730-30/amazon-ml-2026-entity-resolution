"""Learn normalization dictionaries from TRAIN ground-truth pairs only (no external data).

1. translit: native-script name token -> Latin token (names are token-by-token transliterations, 100% alignable).
2. region_alias: address component variants -> S1 form (e.g. 'north carolina'->'nc', 'mh'->'maharashtra',
   'महाराष्ट्र'->'maharashtra'), learned from single-component differences between true pairs.
"""
import json, os, re, sys, time
from collections import Counter, defaultdict
import numpy as np
import pyarrow.compute as pc
from common import WORK, raw_table, id_to_int, gt_arrays, lookup
from normalize import SPLIT, INDIC, DOTTED, APOS, strip_accents


def pre(s):
    """Light pre-cleaning: join dotted abbreviations, drop apostrophes, '&' -> 'and'."""
    s = DOTTED.sub(lambda m: m.group(1).replace(".", ""), s)
    return APOS.sub("", s).replace("&", " and ")


def comp_key(c):
    """Normalise one address component so equal components compare equal (native scripts kept)."""
    c = c.strip().strip('"').strip()
    return c if INDIC.search(c) else strip_accents(c).lower()


def main(max_pairs_region=3_000_000):
    """Learn the transliteration dictionary and the address-alias map from labelled TRAIN pairs
    (saved to work/dicts.json).
    """
    t0 = time.time()
    rec_ids, rec_s1 = gt_arrays()
    s1 = raw_table("train", "source1")
    s1_ids = id_to_int(s1["entity_id"]); o = np.argsort(s1_ids); s1_ids = s1_ids[o]
    s1_name = np.array(s1["business_name"].to_pylist(), dtype=object)[o]
    s1_addr = np.array(s1["business_address"].to_pylist(), dtype=object)[o]
    del s1
    tdict = defaultdict(Counter)
    alias, seen = defaultdict(Counter), Counter()
    rng = np.random.default_rng(0)
    n_pairs = 0
    for src in ["source2", "source3"]:
        t = raw_table("train", src)
        ids = id_to_int(t["entity_id"])
        s1_of = lookup(rec_ids, rec_s1, ids)
        m = s1_of >= 0
        pos = np.searchsorted(s1_ids, s1_of[m])
        names = np.array(t["business_name"].to_pylist(), dtype=object)[m]
        addrs = np.array(t["business_address"].to_pylist(), dtype=object)[m]
        # --- transliteration pairs
        nat = np.array([bool(INDIC.search(x)) for x in names])
        for nm, p in zip(names[nat], pos[nat]):
            a = [w for w in SPLIT.split(pre(nm)) if w]
            b = [w for w in SPLIT.split(pre(s1_name[p])) if w]
            if len(a) == len(b):
                for x, y in zip(a, b):
                    if INDIC.search(x):
                        tdict[x][strip_accents(y).lower()] += 1
        # --- region/component alias pairs (subsample)
        sel = rng.random(len(addrs)) < max_pairs_region / (2 * len(addrs))
        for ad, p in zip(addrs[sel], pos[sel]):
            if not ad:
                continue
            rc = {comp_key(c) for c in ad.split(",") if c.strip()}
            sc = {comp_key(c) for c in s1_addr[p].split(",") if c.strip()}
            for c in rc:
                seen[c] += 1
            d1, d2 = rc - sc, sc - rc
            if 1 <= len(d1) <= 3 and 1 <= len(d2) <= 3:
                for x in d1:
                    for y in d2:
                        alias[x][y] += 1
            n_pairs += 1
        print(src, "done", f"{time.time()-t0:.0f}s", flush=True)
        del t
    translit = {k: v.most_common(1)[0][0] for k, v in tdict.items()}
    region = {}
    for x, cnt in alias.items():
        y, c = cnt.most_common(1)[0]
        if c >= 30 and c / seen[x] >= 0.5 and not any(ch.isdigit() for ch in x):
            region[x] = y
    json.dump({"translit": translit, "region_alias": region}, open(os.path.join(WORK, "dicts.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"translit entries: {len(translit)} | region aliases: {len(region)} | pairs used for aliases: {n_pairs}")
    print("sample aliases:", list(region.items())[:40])


if __name__ == "__main__":
    main()
