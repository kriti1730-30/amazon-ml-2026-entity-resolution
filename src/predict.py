"""Test inference: candidates -> context + pair features (streamed) -> model -> decisions -> both output TSVs.

candidate_pairs.tsv  = exactly the (S1, record) pairs scored by the model (the top-K blocking list of every
                       record, inverted to per-S1 lists).
matching_results.tsv = each record assigned to its most probable S1 if p >= tau and the runner-up is not also
                       likely (so every match is also a candidate, and no record is matched to two S1 entities).

Memory-safe: context features are computed in blocks of ~3M pairs (global graph statistics come from the light
rank-0 edge table), and every finished country is checkpointed to WORK/scored/<tag>_<country>.parquet, so a crash
never loses finished work and re-runs resume.

Usage:
  python predict.py v3                                   # score all countries with model v3 -> submissions/v3
  python predict.py v3 --out-tag v4 --llr llr_test.json --countries France --base v3
                                                         # re-score France only with another word dictionary,
                                                         # reuse v3 scores for the other countries -> submissions/v4
  python predict.py v6b --llr llr_test.json --countries France --base v3 --swap --tau 0.7
                                                         # v6b = France self-trained model, same threshold as v3
"""
import argparse, gc, json, os, shutil, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb

from common import WORK, OUT, int_to_id
from dataset import load_cands, add_context, rank0_edges, record_keys, CTX_COLS
from features import pair_features, PAIR_COLS, _init, FieldStore
from make_trainset import name_df
from robust import robustify
from train_eval import decide
from swap_rule import learn_stats, sibling_words, filter_matches
from numedit import numedit_features, NUMEDIT_COLS

K = int(os.environ.get("ER_K", 5))
SCORED = os.path.join(WORK, "scored")


def score_country(split, c, model, feats, llr, robust, ckpt, block_rows=3_000_000, chunk=500_000, nn_model="model"):
    """Score all blocking candidates of one test country with the stage-1 model
    (block by block, checkpointed so an interrupted run resumes).
    """
    if os.path.exists(ckpt):
        print(f"  [{split}/{c}] using checkpoint {os.path.basename(ckpt)}", flush=True)
        return pd.read_parquet(ckpt)
    t0 = time.time()
    os.makedirs(SCORED, exist_ok=True)
    ndf, n_s1 = name_df(split, c)
    cand = load_cands(split, c, K)
    edges = rank0_edges(cand)
    rkeys = record_keys(split, c, ["source2", "source3"]).set_index("id")
    skeys = record_keys(split, c, ["source1"]).set_index("id")
    fs1 = FieldStore(split, ("source1",), c); frec = FieldStore(split, ("source2", "source3"), c)
    nn_file = f"{split}_{c}.npy" if nn_model == "model" else f"{split}_{c}__{nn_model}.npy"
    nnf = np.load(os.path.join(WORK, "nn", nn_file)) if "nn_logit" in feats else None   # v11+
    if nnf is not None:
        assert len(nnf) == len(cand)
    starts = np.flatnonzero(cand["rank"].to_numpy() == 0)
    probs = np.zeros(len(cand), np.float32)
    part = ckpt + ".part.npz"                                  # block-level progress: a killed run resumes here
    a0 = 0
    if os.path.exists(part):
        z = np.load(part)
        if len(z["probs"]) == len(cand):
            probs, a0 = z["probs"], int(z["a0"])
            print(f"  [{split}/{c}] resuming from block checkpoint at {a0:,}/{len(cand):,}", flush=True)
    with Pool(6, initializer=_init, initargs=(llr, ndf, n_s1)) as pool:
        while a0 < len(cand):
            i = np.searchsorted(starts, a0 + block_rows)
            b0 = int(starts[i]) if i < len(starts) else len(cand)       # blocks end on record boundaries
            blk = cand.iloc[a0:b0].copy()
            add_context(blk, split, c, edges=edges, rkeys=rkeys, skeys=skeys)
            for s in range(0, len(blk), chunk):
                ch = blk.iloc[s:s + chunk]
                a = fs1.get(ch["s1"].to_numpy(), ["core", "legal", "addr", "nums"])
                b = frec.get(ch["rec"].to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
                F = pd.DataFrame(pair_features(a, b, pool=pool), columns=PAIR_COLS)
                for col in CTX_COLS:
                    F[col] = ch[col].to_numpy()
                if NUMEDIT_COLS[0] in feats:                   # v7+: house-number edit types
                    ne = numedit_features(skeys.fnum.reindex(ch["s1"]).to_numpy(), rkeys.fnum.reindex(ch["rec"]).to_numpy())
                    for col in NUMEDIT_COLS:
                        F[col] = ne[col]
                if nnf is not None:
                    F["nn_logit"] = nnf[a0 + s:a0 + s + len(ch), 0]; F["nn_cos"] = nnf[a0 + s:a0 + s + len(ch), 1]
                if robust:
                    robustify(F, n_s1)
                probs[a0 + s:a0 + s + len(ch)] = model.predict(F[feats])
            a0 = b0
            with open(part + ".tmp", "wb") as fh:
                np.savez(fh, probs=probs, a0=a0)
            os.replace(part + ".tmp", part)
            print(f"  [{split}/{c}] scored {a0:,}/{len(cand):,}  {time.time()-t0:.0f}s", flush=True)
            del blk; gc.collect()
    out = pd.DataFrame({"rec": cand.rec.to_numpy(), "s1": cand.s1.to_numpy(), "p": probs, "country": c})
    os.makedirs(SCORED, exist_ok=True)
    out.to_parquet(ckpt + ".tmp", index=False); os.replace(ckpt + ".tmp", ckpt)
    if os.path.exists(part):
        os.remove(part)
    return out


def write_outputs(scored, s1_ids, tau, out_dir, ambig=1.01, swap=False, split="test"):
    """Write candidate_pairs.tsv (all scored pairs) and matching_results.tsv
    (best S1 per record if p >= tau, ambiguous records skipped, optional sibling filter).
    """
    os.makedirs(out_dir, exist_ok=True)

    def dump(pairs, path, col):
        """Write one TSV row per S1 entity with a comma-separated list of record ids."""
        g = pairs.groupby("s1")["rec"].apply(lambda x: ",".join(int_to_id(v) for v in x))
        lists = g.reindex(s1_ids).fillna("")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"source1_entity_id\t{col}\n")
            for sid, l in zip(s1_ids, lists.to_numpy()):
                f.write(f"{int_to_id(sid)}\t{l}\n")

    cand = scored[["s1", "rec"]].drop_duplicates()
    cpath = os.path.join(out_dir, "candidate_pairs.tsv")
    dump(cand, cpath, "candidate_entity_ids")
    canon = os.path.join(os.path.dirname(out_dir), "_candidate_pairs_canonical.tsv")   # identical across versions:
    import filecmp                                                                      # store once, hard-link the rest
    if os.path.exists(canon) and filecmp.cmp(canon, cpath, shallow=False):
        os.remove(cpath); os.link(canon, cpath)
    elif not os.path.exists(canon):
        os.link(cpath, canon)
    parts = []
    for c, sc in scored.groupby("country", sort=True):
        t = tau.get(c, tau.get("*")) if isinstance(tau, dict) else tau
        ms1, mrec = decide(sc, sc["p"].to_numpy(), t, ambig)
        if swap:                                        # label-free word-substitution sibling filter (swap_rule.py)
            sw = sibling_words(learn_stats(split, c))
            keep = filter_matches(split, c, ms1, mrec, sw)
            print(f"  [{c}] tau {t} | swap filter: {len(sw):,} sibling words; removed {(~keep).sum():,} of {len(keep):,} matches", flush=True)
            ms1, mrec = ms1[keep], mrec[keep]
        parts.append(pd.DataFrame({"s1": ms1, "rec": mrec}))
    match = pd.concat(parts, ignore_index=True)
    dump(match, os.path.join(out_dir, "matching_results.tsv"), "matched_entity_ids")
    print(f"wrote {out_dir}: {len(cand):,} candidate pairs, {len(match):,} matches, "
          f"{np.isin(s1_ids, match.s1.to_numpy()).mean():.3f} of S1 have >=1 match", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score test candidates and write both submission files.")
    ap.add_argument("model", help="model tag, e.g. v3 (reads WORK/models/lgb_<tag>.txt/.json)")
    ap.add_argument("--out-tag", default=None, help="submission version name (default = model tag)")
    ap.add_argument("--llr", default=None, help="override word log-odds dictionary (e.g. llr_test.json)")
    ap.add_argument("--countries", nargs="*", default=None, help="score only these countries ...")
    ap.add_argument("--base", default=None, help="... and take the other countries' scores from these versions "
                                                 "(comma list, first existing checkpoint wins, e.g. v4,v3)")
    ap.add_argument("--swap", action="store_true", help="apply the word-substitution sibling filter")
    ap.add_argument("--tau", type=float, default=None, help="override the model's decision threshold (it also applies "
                                                            "to reused --base scores, so keep it equal to theirs)")
    ap.add_argument("--score-only", action="store_true", help="only score (checkpoint) the --countries, write no files")
    ap.add_argument("--tau-map", default=None, help="per-country thresholds overriding --tau, e.g. India=0.8,US=0.8")
    args = ap.parse_args()
    tag = args.out_tag or args.model
    meta = json.load(open(os.path.join(WORK, "models", f"lgb_{args.model}.json")))
    model = lgb.Booster(model_file=os.path.join(WORK, "models", f"lgb_{args.model}.txt"))
    llr = json.load(open(os.path.join(WORK, args.llr))) if args.llr else meta.get("llr", {})
    s1_all = pq.read_table(os.path.join(WORK, "norm", "test_source1.parquet"), columns=["id", "country"]).to_pandas()
    all_countries = sorted(s1_all.country.unique())
    parts = []
    for c in all_countries:
        if args.countries is None or c in args.countries:
            parts.append(score_country("test", c, model, meta["feats"], llr, meta.get("robust", False),
                                       os.path.join(SCORED, f"{tag}_{c}.parquet"), nn_model=meta.get("nn_model", "model")))
        elif not args.score_only:
            path = next(p for p in (os.path.join(SCORED, f"{b}_{c}.parquet") for b in args.base.split(",")) if os.path.exists(p))
            print(f"  [{c}] reusing {os.path.basename(path)}", flush=True)
            parts.append(pd.read_parquet(path))
    if args.score_only:
        raise SystemExit(0)
    scored = pd.concat(parts, ignore_index=True)
    ver_dir = os.path.join(os.path.dirname(OUT), "submissions", tag)   # every version keeps its own folder
    tau = args.tau if args.tau is not None else meta["tau"]
    if args.tau_map:
        tau = {"*": tau, **{k: float(v) for k, v in (x.split("=") for x in args.tau_map.split(","))}}
    print(f"decision threshold tau = {tau}", flush=True)
    write_outputs(scored, s1_all.id.to_numpy(), tau, ver_dir, meta.get("ambig", 1.01), swap=args.swap)
    os.makedirs(OUT, exist_ok=True)                                     # output/ always holds the latest
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        shutil.copy(os.path.join(ver_dir, f), os.path.join(OUT, f))
