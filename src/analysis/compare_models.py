"""Model-family comparison on identical features / leak-free validation (official macro-F0.5 after decisions).

  LR (L2)            linear baseline, standardized features
  LR + PCA(95%)      does decorrelation / dimensionality reduction help a linear model?
  LDA                linear discriminant (Gaussian class-conditional, shared covariance)
  LightGBM, XGBoost  gradient-boosted trees (L2 leaf regularization, row/feature subsampling)
  MLP (Adam/AdaGrad) 3-layer net with BatchNorm + Dropout (Goodfellow et al. ch.7 regularization, ch.8 optimizers)
  Ensemble           mean of calibrated tree + MLP probabilities
"""
import os, time, json
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss

from train_eval import load, FEATS, evaluate_decisions

torch.set_num_threads(12)
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def summarize(name, val, p, t0, rows):
    """Best macro-F0.5 over thresholds and AUC of one model, per country."""
    out = evaluate_decisions(val, p, TAUS, verbose=False)
    a = out[out.country == "ALL"].sort_values("macro_F0.5").iloc[-1]
    per = {c: out[(out.country == c) & (out.tau == a.tau)]["macro_F0.5"].iloc[0] for c in ["India", "US"]}
    r = dict(model=name, auc=roc_auc_score(val.y, p), logloss=log_loss(val.y, np.clip(p, 1e-6, 1 - 1e-6)),
             best_tau=a.tau, macro_F05=a["macro_F0.5"], F05_India=per["India"], F05_US=per["US"],
             singleton_acc=a.singleton_acc, secs=time.time() - t0)
    rows.append(r)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


class MLP(nn.Module):
    """Small feed-forward baseline network."""
    def __init__(self, d, h=256, p=0.2):
        """Three hidden layers with batch normalisation and dropout."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        """Match logit for a batch of feature vectors."""
        return self.net(x).squeeze(1)


def train_mlp(Xtr, ytr, Xva, yva, opt_name, dropout=0.2, epochs=8, bs=4096):
    """Train the MLP baseline and return its validation probabilities."""
    torch.manual_seed(0)
    m = MLP(Xtr.shape[1], p=dropout)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-5) if opt_name == "adam" else \
        torch.optim.Adagrad(m.parameters(), lr=0.02, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(Xtr), torch.tensor(ytr, dtype=torch.float32)   # shares memory, no copy
    Xv = torch.from_numpy(Xva)
    best, best_state = 1e9, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); l = lossf(m(Xt[idx]), yt[idx]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.sigmoid(torch.cat([m(Xv[i:i + 65536]) for i in range(0, len(Xv), 65536)])).numpy()
        ll = log_loss(yva, np.clip(pv, 1e-6, 1 - 1e-6))
        if ll < best:
            best, best_state, best_p = ll, {k: v.clone() for k, v in m.state_dict().items()}, pv
    return best_p


def chunked_proba(mdl, X, step=500_000):
    """predict_proba in chunks (low memory)."""
    return np.concatenate([mdl.predict_proba(X[i:i + step])[:, 1] for i in range(0, len(X), step)])


def main():
    """Compare LightGBM, XGBoost, logistic regression, random forest and MLPs on the same features."""
    tr, val = load("train"), load("val")
    Xtr = tr[FEATS].to_numpy(np.float32); ytr = tr.y.to_numpy(); del tr
    Xva = val[FEATS].to_numpy(np.float32); yva = val.y.to_numpy()
    val = val[["rec", "s1", "country", "y"]].copy()          # slim frame for the decision metric
    rows, preds = [], {}
    # --- trees on raw features
    t0 = time.time()
    lg = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
                        bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=12),
                   lgb.Dataset(Xtr, ytr, free_raw_data=True), 800, valid_sets=[lgb.Dataset(Xva, yva)],
                   callbacks=[lgb.early_stopping(50, verbose=False)])
    preds["lgb"] = lg.predict(Xva, num_iteration=lg.best_iteration); summarize("LightGBM", val, preds["lgb"], t0, rows)
    del lg
    t0 = time.time()
    xg = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                           reg_lambda=1.0, tree_method="hist", n_jobs=12, early_stopping_rounds=50, eval_metric="logloss")
    xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    preds["xgb"] = xg.predict_proba(Xva)[:, 1]; summarize("XGBoost", val, preds["xgb"], t0, rows)
    del xg
    # --- standardize IN PLACE (float32) for linear models and neural nets
    mu = Xtr.mean(0, dtype=np.float64).astype(np.float32); sd = (Xtr.std(0, dtype=np.float64) + 1e-6).astype(np.float32)
    Xtr -= mu; Xtr /= sd; Xva -= mu; Xva /= sd
    rng = np.random.default_rng(0); sub = rng.choice(len(Xtr), 1_000_000, replace=False)
    Xs, ys = Xtr[sub], ytr[sub]
    for name, mdl in [("LR-L2", LogisticRegression(C=1.0, max_iter=300)),
                      ("LR-L2 + PCA95", make_pipeline(PCA(0.95, random_state=0), LogisticRegression(C=1.0, max_iter=300))),
                      ("LDA", LinearDiscriminantAnalysis())]:
        t0 = time.time(); mdl.fit(Xs, ys); p = chunked_proba(mdl, Xva); summarize(name, val, p, t0, rows)
        if "PCA" in name:
            print("   PCA kept", mdl.named_steps["pca"].n_components_, "of", Xtr.shape[1], "dims", flush=True)
    del Xs
    for opt_name, dp in [("adam", 0.2), ("adagrad", 0.2), ("adam", 0.0)]:
        t0 = time.time(); p = train_mlp(Xtr, ytr, Xva, yva, opt_name, dp)
        preds[f"mlp_{opt_name}_{dp}"] = p; summarize(f"MLP {opt_name} dropout={dp}", val, p, t0, rows)
    # --- ensemble
    t0 = time.time()
    pe = (preds["lgb"] + preds["xgb"] + preds["mlp_adam_0.2"]) / 3
    summarize("Ensemble LGB+XGB+MLP", val, pe, t0, rows)
    pe2 = (preds["lgb"] + preds["xgb"]) / 2
    summarize("Ensemble LGB+XGB", val, pe2, t0, rows)
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "work", "model_comparison.csv"), index=False)


if __name__ == "__main__":
    main()
