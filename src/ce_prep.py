"""Stage-2 (cross-encoder) data preparation: the UNCERTAIN BAND of LightGBM decisions, exported as raw text pairs.

Why a band: on validation, pairs whose record-best or own LightGBM p lies in [0.003, 0.997] are only ~9 % of pairs but
contain ~98.5 % of all decision errors. A cross-encoder that reads both records jointly (attention over characters /
subwords of name + address) only needs to re-score these.

  python ce_prep.py oof        # 2-fold out-of-fold LightGBM (v11 features) on the TRAIN pair set -> hard-pair selection
  python ce_prep.py export     # -> WORK/ce/{train,val,test}.parquet   (raw + normalized text, ids, p_lgb, y)
  python ce_prep.py export_test   # test band only (inference from shipped models)
"""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import WORK
from stage_metrics import raw_fields
from features import FieldStore

CE = os.path.join(WORK, "ce")
LO, HI = 0.003, 0.997
os.environ.setdefault("ER_ROBUST", "1"); os.environ.setdefault("ER_NUMEDIT", "1"); os.environ.setdefault("ER_NN", "1")
from train_eval import load, FEATS                                           # noqa: E402  (reads the env flags above)


def band_mask(df, p):
    """Uncertain-band rows: the pair (or its record's best pair) has LO <= p <= HI."""
    best = pd.Series(p, index=df.index).groupby(df.rec.to_numpy()).transform("max").to_numpy()
    return ((best >= LO) & (best <= HI)) | ((p >= LO) & (p <= HI))


def oof():
    """Out-of-fold stage-1 probabilities for the training pairs (2 folds by record)."""
    tr = load("train")
    params = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12)
    fold = (tr.rec.to_numpy() % 2)
    p = np.zeros(len(tr), np.float32)
    for f in [0, 1]:
        t0 = time.time()
        m = lgb.train(params, lgb.Dataset(tr.loc[fold != f, FEATS], tr.y[fold != f]), num_boost_round=700)
        p[fold == f] = m.predict(tr.loc[fold == f, FEATS])
        print(f"fold {f}: trained on {(fold != f).sum():,} pairs, predicted {(fold == f).sum():,}  ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(CE, exist_ok=True)
    np.save(os.path.join(CE, "oof_train.npy"), p)
    b = band_mask(tr, p)
    print(f"train band: {b.sum():,} of {len(tr):,} pairs ({b.mean():.3f}); positives in band {tr.y[b].mean():.3f}", flush=True)


def texts(split, country, s1, rec):
    """Raw and normalised text of both sides of each pair (cross-encoder input)."""
    A = raw_fields(split, s1, ["source1"]); B = raw_fields(split, rec, ["source2", "source3"])
    na = FieldStore(split, ("source1",), country).get(s1, ["core", "legal", "addr"])
    nb = FieldStore(split, ("source2", "source3"), country).get(rec, ["core", "legal", "addr"])
    return pd.DataFrame({
        "a_name": A.name.fillna("").to_numpy(), "a_addr": A.addr.fillna("").to_numpy(),
        "b_name": B.name.fillna("").to_numpy(), "b_addr": B.addr.fillna("").to_numpy(),
        "a_norm": [f"{c} | {l} || {a}" for c, l, a in zip(na["core"], na["legal"], na["addr"])],
        "b_norm": [f"{c} | {l} || {a}" for c, l, a in zip(nb["core"], nb["legal"], nb["addr"])]})


def export():
    """Export the cross-encoder text pairs: training band (+10 % easy pairs) and validation band."""
    os.makedirs(CE, exist_ok=True)
    rng = np.random.default_rng(0)
    # ---- train: band pairs (out-of-fold p) + 10 % of the easy pairs
    tr = load("train"); p = np.load(os.path.join(CE, "oof_train.npy"))
    b = band_mask(tr, p); keep = b | (rng.random(len(tr)) < 0.10)
    parts = []
    for c in ["India", "US"]:
        x = tr[keep & (tr.country == c).to_numpy()]
        t = texts("train", c, x.s1.to_numpy(), x.rec.to_numpy())
        parts.append(pd.concat([x[["s1", "rec", "y"]].reset_index(drop=True), t], axis=1).assign(
            country=c, p_lgb=p[keep & (tr.country == c).to_numpy()], band=b[keep & (tr.country == c).to_numpy()]))
        print(f"train/{c}: {len(x):,} pairs", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(os.path.join(CE, "train.parquet"), index=False); del tr, parts
    # ---- val: band pairs with v11 predictions (for fitting / evaluating the combiner)
    val = load("val"); pv = np.load(os.path.join(WORK, "models", "val_pred_v11.npy"))
    b = band_mask(val, pv); parts = []
    for c in ["India", "US"]:
        m = b & (val.country == c).to_numpy(); x = val[m]
        t = texts("train", c, x.s1.to_numpy(), x.rec.to_numpy())
        parts.append(pd.concat([x[["s1", "rec", "y"]].reset_index(drop=True), t], axis=1).assign(country=c, p_lgb=pv[m], row=np.flatnonzero(m)))
        print(f"val/{c}: {len(x):,} band pairs", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(os.path.join(CE, "val.parquet"), index=False); del val, parts
    export_test()


def export_test():
    """Test band only (inference path; needs WORK/scored/v11_{India,US} and v6b_France)."""
    os.makedirs(CE, exist_ok=True)
    for c, tag in [("India", "v11"), ("US", "v11"), ("France", "v6b")]:
        d = pd.read_parquet(os.path.join(WORK, "scored", f"{tag}_{c}.parquet"), columns=["rec", "s1", "p"])
        m = band_mask(d, d.p.to_numpy()); x = d[m]
        t = texts("test", c, x.s1.to_numpy(), x.rec.to_numpy())
        out = pd.concat([x[["s1", "rec"]].reset_index(drop=True), t], axis=1).assign(country=c, p_lgb=x.p.to_numpy(), row=np.flatnonzero(m))
        out.to_parquet(os.path.join(CE, f"test_{c}.parquet"), index=False)
        print(f"test/{c}: {len(x):,} band pairs of {len(d):,}", flush=True)


def export_fr(n_per_group=60_000):
    """US/India train band pairs + a stratified sample of French pseudo-labelled pairs (pseudo2_France, rule-based labels
    verified on train; see make_pseudo.py) -> WORK/ce/train_fr.parquet, for a France-aware cross-encoder."""
    rng = np.random.default_rng(3)
    base = pd.read_parquet(os.path.join(CE, "train.parquet"))
    ps = pd.read_parquet(os.path.join(WORK, "ds", "pseudo2_France.parquet"), columns=["s1", "rec", "y", "pseudo_group"])
    recs = []
    for g, d in ps.groupby("pseudo_group"):
        r = d.rec.unique(); recs.append(rng.choice(r, size=min(n_per_group // 5, len(r)), replace=False))
    x = ps[ps.rec.isin(np.concatenate(recs))].reset_index(drop=True)
    t = texts("test", "France", x.s1.to_numpy(), x.rec.to_numpy())
    fr = pd.concat([x[["s1", "rec", "y"]], t], axis=1).assign(country="France", p_lgb=np.nan, band=True)
    out = pd.concat([base, fr[base.columns]], ignore_index=True)
    out.to_parquet(os.path.join(CE, "train_fr.parquet"), index=False)
    print(f"train_fr: {len(base):,} US/India + {len(fr):,} French pseudo pairs (pos {fr.y.mean():.3f}) -> train_fr.parquet", flush=True)


def export_camfr():
    """Training set of the CamemBERT French specialist: all French pseudo pairs of train_fr.parquet + an equal-size
    random sample of US/India band pairs (true labels) -> WORK/ce/train_camfr.parquet."""
    d = pd.read_parquet(os.path.join(CE, "train_fr.parquet"))
    fr = d[d.country == "France"]
    ui = d[(d.country != "France") & d.band].sample(n=len(fr), random_state=4)
    out = pd.concat([ui, fr], ignore_index=True).sample(frac=1, random_state=5).reset_index(drop=True)
    out.to_parquet(os.path.join(CE, "train_camfr.parquet"), index=False)
    print(f"train_camfr: {len(ui):,} US/India band + {len(fr):,} French pseudo pairs", flush=True)


if __name__ == "__main__":
    {"oof": oof, "export": export, "export_test": export_test, "export_fr": export_fr, "export_camfr": export_camfr}[sys.argv[1]]()
