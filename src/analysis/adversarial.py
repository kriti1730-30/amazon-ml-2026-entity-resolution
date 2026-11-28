"""Adversarial validation: can a classifier tell VALIDATION (train distribution) pairs from TEST pairs?
Features it uses to separate them are distribution-shifted between train and test -> generalisation risk."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import WORK
from dataset import load_cands, add_context, CTX_COLS
from features import FieldStore, pair_features, PAIR_COLS, _init
from make_trainset import name_df
from train_eval import DS

if __name__ == "__main__":
    meta = json.load(open(f"{WORK}/models/lgb_v2.json")); F = meta["feats"]
    c = "US"
    v = pd.read_parquet(f"{DS}/val_{c}.parquet", columns=F); v = v[v["rank"] == 0].sample(150_000, random_state=0)
    cand = load_cands("test", c, 5); add_context(cand, "test", c)
    t = cand[cand["rank"] == 0].sample(150_000, random_state=0); del cand
    ndf, n = name_df("test", c); _init(meta["llr"], ndf, n)
    a = FieldStore("test", ("source1",), c).get(t.s1.to_numpy(), ["core", "legal", "addr", "nums"])
    b = FieldStore("test", ("source2", "source3"), c).get(t.rec.to_numpy(), ["core", "legal", "alt", "web", "addr", "nums", "nflags", "aflags"])
    X = pd.DataFrame(pair_features(a, b, pool=None), columns=PAIR_COLS)
    for col in CTX_COLS: X[col] = t[col].to_numpy()
    D = pd.concat([v[F].assign(is_test=0), X[F].assign(is_test=1)], ignore_index=True)
    idx = np.random.default_rng(0).permutation(len(D)); tr, te = idx[:200_000], idx[200_000:]
    m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, verbose=-1, num_threads=12),
                  lgb.Dataset(D.iloc[tr][F], D.iloc[tr].is_test), 200)
    auc = roc_auc_score(D.iloc[te].is_test, m.predict(D.iloc[te][F]))
    print(f"adversarial AUC (0.5 = no shift): {auc:.4f}")
    imp = pd.Series(m.feature_importance("gain"), index=F); imp = (imp / imp.sum()).sort_values(ascending=False)
    print("most shifted features:\n", imp.head(12).round(3).to_string())
    # drop the top-shifted features one group at a time and re-measure
    for drop in [["sup_num", "sup_core", "sup_total"], ["sup_num", "sup_core", "sup_total", "s1_n0", "s1_selfnum_n0"]]:
        G = [f for f in F if f not in drop]
        m2 = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=63, verbose=-1, num_threads=12),
                       lgb.Dataset(D.iloc[tr][G], D.iloc[tr].is_test), 200)
        print(f"without {drop}: adversarial AUC {roc_auc_score(D.iloc[te].is_test, m2.predict(D.iloc[te][G])):.4f}")
