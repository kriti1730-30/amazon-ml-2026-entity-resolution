"""Second-pass candidate retrieval for UNMATCHED records that have an address.

The first blocking pass keys on RARE tokens, so a record whose address was cut to "house number + city" or whose name
was replaced finds nothing distinctive and its true S1 never enters the top-10. Second pass: character-trigram TF-IDF of
the name + word TF-IDF of the FULL address (common words included), equal weights, top-k S1 per record, excluding the
S1 already in its top-10. New pairs get the ORIGINAL blocking score (same hashed-token cosine as run_blocking.py) and
ranks 10.., so the stage-1 model sees the same kind of candidate context as in training, then are scored exactly like
k10_test.py. A record takes its best new S1 when p >= t_new and it beats its previous best.

  python second_pass.py val  [tag=v17]              -> val experiment (F with distractor x1 / x2)
  python second_pass.py test <base_scored> <base_sub> <out_tag> <t_new> [countries]
"""
import json, os, sys, time, gc
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
import scipy.sparse as sp
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer

from common import WORK, OUT, gt_arrays, lookup, int_to_id
from dataset import add_context, record_keys
from features import FieldStore, pair_features, PAIR_COLS, _init
from make_trainset import name_df
from numedit import numedit_features, NUMEDIT_COLS
from robust import robustify
from train_eval import decide
import blocking as BL
import nn_pair

FIELDS = ["core", "alt", "web", "addr", "nums"]
K_NEW = 4
MODE = os.environ.get("ER_SP_MODE", "k20")   # k20 (fast, consistent) or trigram
CTX = ["score", "rank", "margin", "top1", "top2", "n_close", "is_s3", "s1_n0", "sup_total", "sup_num", "sup_core",
       "s1_selfnum_n0", "b_fnum_is_s1num", "s1_name_cnt", "s1_addr_cnt", "rec_same_name_cands"]


def s1_table(split, c):
    """Normalised S1 fields of one country."""
    t = pq.read_table(os.path.join(WORK, "norm", f"{split}_source1.parquet"), columns=["id", "country"] + FIELDS)
    return t.filter(pc.equal(t["country"], c)).to_pandas()


def retrieve(split, c, recs, t0):
    """-> DataFrame rec, s1, score(original blocking cosine) for up to K_NEW new S1 per record."""
    s1 = s1_table(split, c)
    fr = FieldStore(split, ("source2", "source3"), c)
    R = pd.DataFrame(fr.get(np.asarray(recs), FIELDS)); R["id"] = np.asarray(recs)
    R = R[R.addr.str.strip() != ""].reset_index(drop=True)
    vn = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, max_df=0.01, sublinear_tf=True, dtype=np.float32)
    va = TfidfVectorizer(token_pattern=r"[a-z0-9]+", min_df=2, max_df=0.05, sublinear_tf=True, dtype=np.float32)
    SN = vn.fit_transform(s1.core); SA = va.fit_transform(s1.addr)
    w = np.float32(np.sqrt(0.5))
    S = sp.hstack([SN * w, SA * w]).tocsr(); Q = sp.hstack([vn.transform(R.core) * w, va.transform(R.addr) * w]).tocsr()
    cols, sc = BL.topk_sparse(Q, S.T.tocsr(), K_NEW + 10, chunk=2000)
    print(f"  [{split}/{c}] second-pass retrieval for {len(R):,} records with an address  ({time.time()-t0:.0f}s)", flush=True)
    rr = np.repeat(R.id.to_numpy(), cols.shape[1]); cc = cols.ravel(); qi = np.repeat(np.arange(len(R)), cols.shape[1])
    m = cc >= 0
    new = pd.DataFrame({"rec": rr[m], "s1": s1.id.to_numpy()[cc[m]], "qi": qi[m], "sj": cc[m]})
    old = pd.concat([pq.read_table(os.path.join(WORK, "cands", f"{split}_{c}_{s}.parquet"), columns=["rec", "s1"],
                                   filters=[("rec", "in", pa.array(R.id.to_numpy()))]).to_pandas() for s in ["source2", "source3"]])
    new = new.merge(old.assign(_o=1), on=["rec", "s1"], how="left"); new = new[new._o.isna()].drop(columns="_o")
    new = new.groupby("rec").head(K_NEW).reset_index(drop=True)
    # original blocking cosine for each new pair
    BT, idf = BL.s1_index({f: s1[f].tolist() for f in FIELDS}, max_df=300)
    Bm = BT.T.tocsr()
    ip, ix = BL.hash_fields(R.core.tolist(), R.alt.tolist(), R.web.tolist(), R.addr.tolist(), R.nums.tolist())
    A = BL.build_matrix(ip, ix, idf)
    new["score"] = np.asarray(A[new.qi.to_numpy()].multiply(Bm[new.sj.to_numpy()]).sum(1)).ravel().astype(np.float32)
    print(f"  [{split}/{c}] {len(new):,} new pairs  ({time.time()-t0:.0f}s)", flush=True)
    return new[["rec", "s1", "score"]]


def retrieve_k20(split, c, recs, t0, K=20):
    """Original blocking (same hashed rare-token cosine as run_blocking.py) re-queried with K=20 for the given records;
    returns ranks 10-19 as new candidate pairs with their true blocking scores."""
    s1 = s1_table(split, c)
    BT, idf = BL.s1_index({f: s1[f].tolist() for f in FIELDS}, max_df=300)
    fr = FieldStore(split, ("source2", "source3"), c)
    recs = np.asarray(recs); out = []
    for s in range(0, len(recs), 250_000):
        r = recs[s:s + 250_000]
        f = fr.get(r, FIELDS)
        cols, sc = BL.query(BT, idf, f, K)
        hi = int(os.environ.get("ER_K20_HI", 20))                 # ranks 10..hi-1 (deadline runs: 15)
        cc = cols[:, 10:hi].ravel(); ss = sc[:, 10:hi].ravel(); rr = np.repeat(r, hi - 10)
        m = cc >= 0
        out.append(pd.DataFrame({"rec": rr[m], "s1": s1.id.to_numpy()[cc[m]], "score": ss[m]}))
    new = pd.concat(out, ignore_index=True)
    print(f"  [{split}/{c}] K=20 re-query of {len(recs):,} records -> {len(new):,} rank 10-19 pairs  ({time.time()-t0:.0f}s)", flush=True)
    return new


def score_pairs(split, c, new, model, feats, llr, t0, block=1_500_000):
    """Context over (top-10 + new), stage-1 features, stage-1 probability for the new pairs."""
    recs = new.rec.unique()
    old = pd.concat([pq.read_table(os.path.join(WORK, "cands", f"{split}_{c}_{s}.parquet"), columns=["rec", "s1", "score", "rank"],
                                   filters=[("rec", "in", pa.array(recs))]).to_pandas() for s in ["source2", "source3"]])
    new = new.sort_values(["rec", "score"], ascending=[True, False]).copy()
    new["rank"] = (10 + new.groupby("rec").cumcount()).astype(np.int8)   # ranks 10.. after the stored top-10
    allc = pd.concat([old.assign(_new=0), new.assign(_new=1)], ignore_index=True).sort_values(["rec", "rank"], kind="stable").reset_index(drop=True)
    edges = pd.concat([pq.read_table(os.path.join(WORK, "cands", f"{split}_{c}_{s}.parquet"), columns=["rec", "s1", "rank"],
                                     filters=[("rank", "=", 0)]).to_pandas()[["rec", "s1"]] for s in ["source2", "source3"]])
    rk = record_keys(split, c, ["source2", "source3"]).set_index("id"); sk = record_keys(split, c, ["source1"]).set_index("id")
    add_context(allc, split, c, edges=edges, rkeys=rk, skeys=sk)
    nw = allc[allc._new == 1].reset_index(drop=True); del allc; gc.collect()
    ndf, n_s1 = name_df(split, c)
    fs1 = FieldStore(split, ("source1",), c); frec = FieldStore(split, ("source2", "source3"), c)
    tok, nnm = nn_pair.load_model()
    P = np.zeros(len(nw), np.float32)
    with Pool(int(os.environ.get("ER_WORKERS", 4)), initializer=_init, initargs=(llr, ndf, n_s1)) as pool:   # fewer workers = less RAM
        for s in range(0, len(nw), block):
            ch = nw.iloc[s:s + block]
            a = fs1.get(ch.s1.to_numpy(), ["core", "legal", "addr", "nums"])
            b = frec.get(ch.rec.to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
            F = pd.DataFrame(pair_features(a, b, pool=pool), columns=PAIR_COLS)
            for col in CTX:
                F[col] = ch[col].to_numpy()
            ne = numedit_features(sk.fnum.reindex(ch.s1).to_numpy(), rk.fnum.reindex(ch.rec).to_numpy())
            for col in NUMEDIT_COLS:
                F[col] = ne[col]
            nf = nn_pair.pair_features(tok, nnm, split, c, ch.s1.to_numpy(), ch.rec.to_numpy(), stores=(fs1, frec))
            F["nn_logit"], F["nn_cos"] = nf[:, 0], nf[:, 1]
            robustify(F, n_s1)
            P[s:s + len(ch)] = model.predict(F[feats])
            print(f"  [{split}/{c}] scored {min(s + block, len(nw)):,}/{len(nw):,} new pairs  ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame({"rec": nw.rec.to_numpy(), "s1": nw.s1.to_numpy(), "p": P})


def load_model(mtag="v11"):
    """Stage-1 LightGBM model, its feature list and word log-odds."""
    meta = json.load(open(os.path.join(WORK, "models", f"lgb_{mtag}.json")))
    return lgb.Booster(model_file=os.path.join(WORK, "models", f"lgb_{mtag}.txt")), meta["feats"], meta.get("llr", {})


def run_val(tag="v17"):
    """Validation experiment: extra candidates for unmatched validation records and the resulting
    macro-F0.5 at several thresholds.
    """
    from train_eval import DS, COUNTRIES, truth_for
    from evaluate import per_entity_f05
    t0 = time.time(); rid, rs1 = gt_arrays(); model, feats, llr = load_model()
    allp = np.load(os.path.join(WORK, "models", f"val_pred_{tag}.npy")); off = 0; rows = []
    for c in COUNTRIES:
        v = pd.read_parquet(os.path.join(DS, f"val_{c}.parquet"), columns=["rec", "s1"]); v["p"] = allp[off:off + len(v)]; off += len(v)
        s1m, recm = decide(v, v.p.to_numpy(), 0.8, 0.5)
        un = np.setdiff1d(v.rec.unique(), recm)
        new = retrieve_k20("train", c, un, t0) if MODE == "k20" else retrieve("train", c, un, t0)
        o = score_pairs("train", c, new, model, feats, llr, t0)
        o["y"] = (lookup(rid, rs1, o.rec.to_numpy()) == o.s1.to_numpy()).astype(np.int8)
        o.to_parquet(os.path.join(WORK, "ds", f"val_{MODE}_{c}.parquet"), index=False)
        s1_ids = np.load(os.path.join(DS, f"val_s1_{c}.npy")); ts1, _ = truth_for(s1_ids)
        ntrue = pd.Series(ts1).value_counts().reindex(s1_ids).fillna(0).to_numpy()
        oldbest = v.groupby("rec").p.max()
        b = o.sort_values("p", ascending=False).drop_duplicates("rec"); b = b[b.p > oldbest.reindex(b.rec).fillna(0).to_numpy()]
        base = pd.DataFrame({"s1": s1m, "rec": recm})
        print(f"[{c}] new pairs {len(o):,}, true among them {int(o.y.sum()):,} (to val S1: {int((o.y.astype(bool) & o.s1.isin(set(s1_ids.tolist()))).sum()):,})")
        for t in [None, 0.8, 0.9, 0.95]:
            add = b[b.p >= t] if t is not None else b.iloc[:0]
            sel = pd.concat([base, add[["s1", "rec"]]]); sel = sel[sel.s1.isin(s1_ids)]
            tr = lookup(rid, rs1, sel.rec.to_numpy())
            g = pd.DataFrame({"s1": sel.s1.to_numpy(), "tp": (tr == sel.s1.to_numpy()).astype(int), "fd": (tr < 0).astype(int),
                              "fo": ((tr >= 0) & (tr != sel.s1.to_numpy())).astype(int)}).groupby("s1").sum().reindex(s1_ids).fillna(0)
            r = {"country": c, "t_new": t, "added_all": len(add), "prec_all": round(float(add.y.mean()), 3) if len(add) else np.nan,
                 "added_valS1": int(add.s1.isin(set(s1_ids.tolist())).sum())}
            for f in [1.0, 2.0]:
                F, _, _ = per_entity_f05((g.tp + g.fo + f * g.fd).to_numpy(), ntrue, g.tp.to_numpy()); r[f"F_x{f:.0f}"] = F.mean()
            rows.append(r); print(r, flush=True)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


def run_test(base, base_sub, out_tag, t_new, countries):
    """Test run: extra candidates for unmatched records, accept the best at p >= t_new,
    write the new submission (additions only).
    """
    t0 = time.time(); model, feats, llr = load_model(); adds, cands = [], []
    SUB = os.path.join(os.path.dirname(OUT), "submissions")   # same folder predict.py writes to
    bm = pd.read_csv(os.path.join(SUB, base_sub, "matching_results.tsv"), sep="\t", dtype=str, keep_default_na=False)
    used = set(r for x in bm.matched_entity_ids for r in x.split(",") if r)
    for c in countries:
        f = os.path.join(WORK, "scored", f"{MODE}_{c}.parquet")
        if os.path.exists(f):
            o = pd.read_parquet(f)
        else:
            sc = pd.read_parquet(os.path.join(WORK, "scored", f"{base}_{c}.parquet"), columns=["rec", "s1", "p"])
            _, recm = decide(sc, sc.p.to_numpy(), 0.8, 0.5)
            oldbest = sc.groupby("rec").p.max(); un = np.setdiff1d(sc.rec.unique(), recm); del sc
            un = np.array([r for r in un if int_to_id(r) not in used])
            new = retrieve_k20("test", c, un, t0) if MODE == "k20" else retrieve("test", c, un, t0)
            o = score_pairs("test", c, new, model, feats, llr, t0)
            o["old"] = oldbest.reindex(o.rec).fillna(0).to_numpy()
            o.to_parquet(f, index=False)
        b = o.sort_values("p", ascending=False).drop_duplicates("rec")
        add = b[(b.p >= t_new) & (b.p > b.old)]
        add = add[~pd.Series([int_to_id(v) for v in add.rec]).isin(used).to_numpy()]
        print(f"[{c}] new pairs {len(o):,}; added at p >= {t_new}: {len(add):,}", flush=True)
        adds.append(add[["s1", "rec"]]); cands.append(o[["s1", "rec"]])
    adds = pd.concat(adds); cands = pd.concat(cands)
    od = os.path.join(SUB, out_tag); os.makedirs(od, exist_ok=True)
    for fname, extra in [("matching_results.tsv", adds), ("candidate_pairs.tsv", cands)]:
        d = pd.read_csv(os.path.join(SUB, base_sub, fname), sep="\t", dtype=str, keep_default_na=False)
        col = d.columns[1]
        ex = extra.groupby("s1").rec.apply(lambda x: ",".join(int_to_id(v) for v in x)); ex.index = [int_to_id(v) for v in ex.index]
        e = ex.reindex(d.source1_entity_id).fillna("").to_numpy()
        d[col] = [",".join(dict.fromkeys(x for x in (a + "," + b).split(",") if x)) for a, b in zip(d[col].to_numpy(), e)]   # no repeated IDs
        d.to_csv(os.path.join(od, fname), sep="\t", index=False, lineterminator="\n")
    if out_tag == "final":                                     # final run: also the official output folder
        import shutil
        os.makedirs(OUT, exist_ok=True)
        for fname in ["matching_results.tsv", "candidate_pairs.tsv"]:
            shutil.copy(os.path.join(od, fname), os.path.join(OUT, fname))
    print(f"wrote {od}: +{len(adds):,} matches  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "val":
        run_val(*(sys.argv[2:] or ["v17"]))
    else:
        run_test(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6:] or ["India", "US"])
