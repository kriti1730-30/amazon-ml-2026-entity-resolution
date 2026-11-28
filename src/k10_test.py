"""K = 10 extension on test (validated on val with _k10.py): records left unmatched by the base decisions get their
blocking ranks 5-9 scored by the stage-1 model v11 (same features as predict.py: pair + context over the 10-list +
house-number edits + BiLSTM + robust rescaling). A record takes its best new S1 when p >= t_new and it beats the
record's old best. Output = base submission + these matches; the scored rank 5-9 pairs are added to the candidates.

  python k10_test.py <base_scored_tag> <base_submission> <out_tag> <t_new> [countries...]
    e.g. python k10_test.py v18c v18ct v28t 0.95 India US
"""
import json, os, sys, time, gc
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import lightgbm as lgb

from common import WORK, OUT, id_to_int, int_to_id
from dataset import add_context, record_keys
from train_eval import decide
from features import FieldStore, pair_features, PAIR_COLS, _init
from make_trainset import name_df
from numedit import numedit_features, NUMEDIT_COLS
from robust import robustify
import nn_pair

SUB = os.path.join(os.path.dirname(OUT), "submissions")   # same folder predict.py writes to
TAU = {"India": 0.8, "US": 0.8, "France": 0.7}


def score_new(c, base, model, feats, llr, t0, recs_per_block=300_000):
    """Score blocking ranks 5-9 of every unmatched record with the stage-1 model (cached)."""
    sc = pd.read_parquet(os.path.join(WORK, "scored", f"{base}_{c}.parquet"), columns=["rec", "s1", "p"])
    _, recm = decide(sc, sc.p.to_numpy(), TAU[c], 0.5)
    oldbest = sc.groupby("rec").p.max()
    un = np.setdiff1d(sc.rec.unique(), recm)
    del sc; gc.collect()
    edges, parts = [], []
    for src in ["source2", "source3"]:
        t = pq.read_table(os.path.join(WORK, "cands", f"test_{c}_{src}.parquet"), columns=["rec", "s1", "score", "rank"])
        edges.append(t.filter(pc.equal(t["rank"], 0)).select(["rec", "s1"]).to_pandas())
        parts.append(t.filter(pc.is_in(t["rec"], value_set=pa.array(un))).to_pandas()); del t
    edges = pd.concat(edges, ignore_index=True)
    c10 = pd.concat(parts, ignore_index=True).sort_values(["rec", "rank"], kind="stable").reset_index(drop=True); del parts
    c10["rank"] = c10["rank"].astype(np.int8)
    rk = record_keys("test", c, ["source2", "source3"]).set_index("id"); sk = record_keys("test", c, ["source1"]).set_index("id")
    ndf, n_s1 = name_df("test", c)
    fs1 = FieldStore("test", ("source1",), c); frec = FieldStore("test", ("source2", "source3"), c)
    tok, nnm = nn_pair.load_model()
    print(f"[{c}] unmatched records {len(un):,}; 10-lists {len(c10):,} rows  ({time.time()-t0:.0f}s)", flush=True)
    out = []
    starts = np.flatnonzero(c10["rank"].to_numpy() == 0)
    with Pool(int(os.environ.get("ER_WORKERS", 4)), initializer=_init, initargs=(llr, ndf, n_s1)) as pool:   # fewer workers = less RAM
        for bi in range(0, len(starts), recs_per_block):
            a0 = starts[bi]; a1 = starts[bi + recs_per_block] if bi + recs_per_block < len(starts) else len(c10)
            blk = c10.iloc[a0:a1].copy()
            add_context(blk, "test", c, edges=edges, rkeys=rk, skeys=sk)
            new = blk[blk["rank"] >= 5].reset_index(drop=True); del blk
            a = fs1.get(new.s1.to_numpy(), ["core", "legal", "addr", "nums"])
            b = frec.get(new.rec.to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
            F = pd.DataFrame(pair_features(a, b, pool=pool), columns=PAIR_COLS)
            for col in ["score", "rank", "margin", "top1", "top2", "n_close", "is_s3", "s1_n0", "sup_total", "sup_num",
                        "sup_core", "s1_selfnum_n0", "b_fnum_is_s1num", "s1_name_cnt", "s1_addr_cnt", "rec_same_name_cands"]:
                F[col] = new[col].to_numpy()
            ne = numedit_features(sk.fnum.reindex(new.s1).to_numpy(), rk.fnum.reindex(new.rec).to_numpy())
            for col in NUMEDIT_COLS:
                F[col] = ne[col]
            nf = nn_pair.pair_features(tok, nnm, "test", c, new.s1.to_numpy(), new.rec.to_numpy(), stores=(fs1, frec))
            F["nn_logit"], F["nn_cos"] = nf[:, 0], nf[:, 1]
            robustify(F, n_s1)
            out.append(pd.DataFrame({"rec": new.rec.to_numpy(), "s1": new.s1.to_numpy(), "p": model.predict(F[feats]).astype(np.float32)}))
            print(f"[{c}] scored {min(bi + recs_per_block, len(starts)):,}/{len(starts):,} records  ({time.time()-t0:.0f}s)", flush=True)
            del new, F, a, b; gc.collect()
    o = pd.concat(out, ignore_index=True)
    o["old"] = oldbest.reindex(o.rec).fillna(0).to_numpy()
    o.to_parquet(os.path.join(WORK, "scored", f"k10_{c}.parquet"), index=False)
    return o


def main(base, base_sub, out_tag, t_new, countries, mtag="v11", llr_file=None):
    """Give unmatched records their best rank 5-9 S1 when p >= t_new, then write the new submission
    (matches added, candidates appended, no repeated ids).
    """
    t0 = time.time()
    meta = json.load(open(os.path.join(WORK, "models", f"lgb_{mtag}.json"))); feats = meta["feats"]
    model = lgb.Booster(model_file=os.path.join(WORK, "models", f"lgb_{mtag}.txt"))
    llr = json.load(open(os.path.join(WORK, llr_file))) if llr_file else meta.get("llr", {})
    if isinstance(llr, str):
        llr = json.load(open(os.path.join(WORK, llr)))
    adds, cands = [], []
    for c in countries:
        f = os.path.join(WORK, "scored", f"k10_{c}.parquet")
        o = pd.read_parquet(f) if os.path.exists(f) else score_new(c, base, model, feats, llr, t0)
        best = o.sort_values("p", ascending=False).drop_duplicates("rec")
        add = best[(best.p >= t_new) & (best.p > best.old)]
        print(f"[{c}] new rank 5-9 pairs {len(o):,}; added matches at p >= {t_new}: {len(add):,}", flush=True)
        adds.append(add[["s1", "rec"]]); cands.append(o[["s1", "rec"]])
    adds = pd.concat(adds); cands = pd.concat(cands)
    bm = pd.read_csv(os.path.join(SUB, base_sub, "matching_results.tsv"), sep="	", dtype=str, keep_default_na=False)
    used = set(r for x in bm.matched_entity_ids for r in x.split(",") if r)
    keep = ~pd.Series([int_to_id(v) for v in adds.rec]).isin(used).to_numpy()   # never give a record a second S1
    print(f"additions skipped because the base submission already matches the record: {(~keep).sum():,}", flush=True)
    adds = adds[keep]
    od = os.path.join(SUB, out_tag); os.makedirs(od, exist_ok=True)
    for fname, extra in [("matching_results.tsv", adds), ("candidate_pairs.tsv", cands)]:
        base_df = pd.read_csv(os.path.join(SUB, base_sub, fname), sep="\t", dtype=str, keep_default_na=False)
        col = base_df.columns[1]
        ex = extra.groupby("s1").rec.apply(lambda x: ",".join(int_to_id(v) for v in x))
        ex.index = [int_to_id(v) for v in ex.index]
        e = ex.reindex(base_df.source1_entity_id).fillna("").to_numpy()
        cur = base_df[col].to_numpy()
        base_df[col] = [",".join(dict.fromkeys(x for x in (a + "," + b).split(",") if x)) for a, b in zip(cur, e)]   # no repeated IDs
        base_df.to_csv(os.path.join(od, fname), sep="\t", index=False, lineterminator="\n")
    if out_tag == "final":                                     # final run: also the official output folder
        import shutil
        os.makedirs(OUT, exist_ok=True)
        for fname in ["matching_results.tsv", "candidate_pairs.tsv"]:
            shutil.copy(os.path.join(od, fname), os.path.join(OUT, fname))
    print(f"wrote {od}: +{len(adds):,} matches, +{len(cands):,} candidate pairs  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("base_sub"); ap.add_argument("out_tag"); ap.add_argument("t_new", type=float)
    ap.add_argument("countries", nargs="*", default=["India", "US"])
    ap.add_argument("--model", default="v11"); ap.add_argument("--llr", default=None)   # France: --model v18f --llr llr_test.json
    a = ap.parse_args()
    main(a.base, a.base_sub, a.out_tag, a.t_new, a.countries, a.model, a.llr)
