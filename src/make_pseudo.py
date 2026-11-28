"""Self-training data for an unlabelled country (France): pseudo-labelled candidate pairs from the TEST graph.

Record-level pseudo labels use only rules verified on labelled train data:
  POS      best candidate p >= 0.97 (current model), house number not sibling-shifted, not a word-substitution
           sibling (swap_rule), runner-up p < 0.5  ->  best candidate = 1, the record's other candidates = 0
           (v6 used exact-number records only: the model then learned "no house number -> reject" for France and
           dropped ~8k records that are 99.5% true on labelled val)
  NEG_SHIFT best candidate at a sibling-offset house number and p < 0.1   (val: 0-7% true; v6 used p < 0.9, but the
           model is calibrated there - p 0.5-0.9 shifted matches are 57-84% true on val)
  NEG_SWAP  best candidate rejected by the word-substitution sibling rule
  NEG_LOW   best candidate p < 0.03 (random sample). With ER_NEGLOW_EXACT=0 (v8 experiment, not used in the final
           submission) records at the S1's exact house number or without a house number are excluded: in France the model is under-confident exactly there (name-replaced records at the exact
           address - acronyms/web/brand names - are 98.5% exact-number vs shifted, yet only 64% accepted vs 85-89% in
           US/India), so p < 0.03 is not evidence of a non-match for them
  -> all candidates of NEG records = 0.
Output: WORK/ds/pseudo_<country>.parquet with the same columns as the train sets.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from common import WORK
from dataset import load_cands, add_context, rank0_edges, record_keys, CTX_COLS
from features import FieldStore, pair_features, PAIR_COLS, _init, SIB_DELTAS
from make_trainset import name_df
from swap_rule import learn_stats, sibling_words, filter_matches

K = 5
NEGLOW_EXACT = os.environ.get("ER_NEGLOW_EXACT", "1") == "1"      # 1 = v6b rule (final), 0 = v8 experiment
POS_P = float(os.environ.get("ER_POS_P", 0.97))   # 0.9 for round 2 (scores from the two-model France consensus)
SIZES = dict(POS=200_000, NEG_SHIFT=120_000, NEG_SWAP=60_000, NEG_LOW=60_000)

if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else "France"
    scores = sys.argv[2] if len(sys.argv) > 2 else "v4_France"
    name = sys.argv[3] if len(sys.argv) > 3 else "pseudo"          # output WORK/ds/<name>_<country>.parquet
    t0 = time.time()
    cand = load_cands("test", c, K)
    sc = pd.read_parquet(os.path.join(WORK, "scored", f"{scores}.parquet"))
    assert len(sc) == len(cand) and (sc.rec.to_numpy() == cand.rec.to_numpy()).all()
    cand["p"] = sc.p.to_numpy(); del sc
    # best and runner-up per record (rows are contiguous per record)
    o = cand.sort_values(["rec", "p"], ascending=[True, False])
    r = o.groupby("rec").cumcount().to_numpy()
    best = o[r == 0].set_index("rec")
    best["p2"] = pd.Series(o.p.to_numpy()[r == 1], index=o.rec.to_numpy()[r == 1]).reindex(best.index).fillna(0)
    rk = record_keys("test", c, ["source2", "source3"]).set_index("id"); sk = record_keys("test", c, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(best.index).to_numpy(); fa = sk.fnum.reindex(best.s1).to_numpy(); ok = (fb >= 0) & (fa >= 0)
    best["exact"] = ok & (fb == fa); best["shift"] = ok & np.isin(fb - fa, list(SIB_DELTAS))
    sw = sibling_words(learn_stats("test", c))
    cand_swap = best[best.exact & (best.p >= 0.5)]
    keep = filter_matches("test", c, cand_swap.s1.to_numpy(), cand_swap.index.to_numpy(), sw)
    swap_neg = set(cand_swap.index.to_numpy()[~keep])
    best["swap_sib"] = best.index.isin(list(swap_neg))
    rng = np.random.default_rng(0)
    groups = {
        "POS": best[(best.p >= POS_P) & ~best["shift"] & ~best.swap_sib & (best.p2 < 0.5)].index.to_numpy(),
        "NEG_SHIFT": best[best["shift"] & (best.p < 0.1)].index.to_numpy(),
        "NEG_SWAP": best[best.swap_sib].index.to_numpy(),
        "NEG_LOW": (best[best.p < 0.03] if NEGLOW_EXACT else best[(best.p < 0.03) & ~best.exact & (fb >= 0)]).index.to_numpy(),
    }
    chosen, lab = [], {}
    for g, ids in groups.items():
        pick = rng.choice(ids, size=min(SIZES[g], len(ids)), replace=False)
        chosen.append(pick); lab.update({x: g for x in pick})
        print(f"[{c}] {g}: {len(ids):,} eligible records, using {len(pick):,}", flush=True)
    chosen = np.concatenate(chosen)
    d = cand[cand.rec.isin(chosen)].drop(columns="p").copy()
    edges = rank0_edges(cand); del cand, o
    add_context(d, "test", c, edges=edges, rkeys=rk, skeys=sk)
    pos_best = best.loc[[x for x in chosen if lab[x] == "POS"], "s1"]
    d["y"] = (d.rec.map(pos_best).to_numpy() == d.s1.to_numpy()).astype(np.int8)
    d["pseudo_group"] = d.rec.map(lab).to_numpy()
    llr = json.load(open(os.path.join(WORK, "llr_test.json")))
    ndf, n_s1 = name_df("test", c)
    a = FieldStore("test", ("source1",), c).get(d.s1.to_numpy(), ["core", "legal", "addr", "nums"])
    b = FieldStore("test", ("source2", "source3"), c).get(d.rec.to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
    with Pool(6, initializer=_init, initargs=(llr, ndf, n_s1)) as pool:
        X = pair_features(a, b, pool=pool)
    for i, col in enumerate(PAIR_COLS):
        d[col] = X[:, i]
    out = os.path.join(WORK, "ds", f"{name}_{c}.parquet")
    d.to_parquet(out, index=False)
    print(f"[{c}] pseudo set: {len(d):,} pairs, {d.rec.nunique():,} records, positive rate {d.y.mean():.3f} -> {out}  ({time.time()-t0:.0f}s)", flush=True)
