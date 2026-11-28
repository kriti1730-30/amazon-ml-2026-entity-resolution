"""Domain adaptation of the word log-odds dictionary to the TEST vocabulary (self-training, no labels).

The train-learned llr.json knows English/Indian sibling qualifiers (holdings, infratech ...) but not French ones
(groupe, developpement, fils ...), which therefore score 0 = "benign". Here we estimate log-odds for words that are
UNKNOWN to the train dictionary from pseudo-labelled test pairs:
  pseudo-negative: best-candidate pairs whose first house number = S1 number + a sibling offset
                   (on labelled validation such pairs are true copies only 2-10% of the time)
  pseudo-positive: best-candidate pairs with the identical first house number and model p >= 0.95
Train-learned entries are never overwritten. Output: WORK/llr_test.json (train dict + adapted entries).
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import WORK
from dataset import load_cands, record_keys
from features import FieldStore, SIB_DELTAS
from llr import compute_diffs, fit_llr


def pseudo_pairs(tag, country):
    """Confident test pairs of one country, used as pseudo-labels for unseen (French) word log-odds."""
    ckpt = os.path.join(WORK, "scored", f"{tag}_{country}.parquet")          # predict.py checkpoint (current format)
    if os.path.exists(ckpt):
        sc = pd.read_parquet(ckpt)
    else:                                                                    # legacy single-file format (v2)
        sc = pq.read_table(os.path.join(WORK, f"test_scored_{tag}.parquet"), filters=[("country", "=", country)]).to_pandas()
    best = sc.sort_values(["rec", "p"], ascending=[True, False]).drop_duplicates("rec")
    rk = record_keys("test", country, ["source2", "source3"]).set_index("id")
    sk = record_keys("test", country, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(best.rec).to_numpy(); fa = sk.fnum.reindex(best.s1).to_numpy()
    ok = (fb >= 0) & (fa >= 0)
    d = fb - fa
    neg = best[ok & np.isin(d, list(SIB_DELTAS))]
    pos = best[ok & (d == 0) & (best.p.to_numpy() >= 0.95)]
    return pos, neg


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v3"
    base = json.load(open(os.path.join(WORK, "llr.json")))
    merged = dict(base)
    with Pool(6) as pool:
        for c in (sys.argv[2:] or ["France", "India", "US"]):
            pos, neg = pseudo_pairs(tag, c)
            pairs = pd.concat([pos.assign(y=1), neg.assign(y=0)], ignore_index=True)
            a = FieldStore("test", ("source1",), c).get(pairs.s1.to_numpy(), ["core", "legal"])
            b = FieldStore("test", ("source2", "source3"), c).get(pairs.rec.to_numpy(), ["core", "legal"])
            diffs = compute_diffs(a["core"], b["core"], a["legal"], b["legal"], pool)
            est = fit_llr(diffs, pairs.y.to_numpy(), min_count=30)
            new = {k: v for k, v in est.items() if k not in base}
            merged.update({k: v for k, v in new.items() if k not in merged})
            s = sorted(new.items(), key=lambda kv: kv[1])
            print(f"[{c}] pseudo-pos {len(pos):,} pseudo-neg {len(neg):,} -> {len(new)} new words; most sibling-like: "
                  f"{[(k, round(v, 1)) for k, v in s[:15]]}", flush=True)
    json.dump(merged, open(os.path.join(WORK, "llr_test.json"), "w"))
    print("merged dictionary size", len(merged))
