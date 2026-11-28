"""Siamese BiLSTM name encoder (subword-aware characters) -> learned name-match features for the LightGBM stack.

Architecture
  text  = normalized core name + ' | ' + legal form            (normalize.py; tokenizer: subword.py)
  embed = char embedding (24) + embedding of the BPE piece the char belongs to (32)
  BiLSTM(hidden 64) over the characters -> masked max-pool ++ mean-pool -> Linear -> tanh -> u in R^64
  pair head: MLP([u, v, |u-v|, u*v]) -> logit        (+ cosine(u, v) as a second feature)
Training data (no stacking leakage): blocking candidates (top-5) of TRAIN-split records that are in neither the
LightGBM training set nor the validation set; label = ground truth. Hard negatives come for free: most wrong
candidates are the generator's sibling businesses (qualifier / legal-form / word swaps, near-identical names).

usage:  python nn_pair.py tokenizer              # learns the BPE subword vocabulary -> WORK/nn/tokenizer.json
        python nn_pair.py train                  # builds pairs, trains, saves WORK/nn/model.pt
        python nn_pair.py ds  train_India ...    # adds nn_logit / nn_cos to WORK/ds/<name>.parquet
        python nn_pair.py test India US France   # writes WORK/nn/test_<country>.npy aligned with load_cands(test, K=5)
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import WORK, gt_arrays, lookup
from dataset import load_cands
from features import FieldStore
from subword import SubwordCharTokenizer

NN = os.path.join(WORK, "nn")
MAXLEN = 56
DIM = 64
NN_COLS = ["nn_logit", "nn_cos"]
NN_MODEL = os.environ.get("ER_NN_MODEL", "model")      # checkpoint name in WORK/nn (model = round 1, model_r2 = resumed)
torch.set_num_threads(12)


def texts(split, country, ids, side, store=None):
    """'core | legal' name strings of the given ids (BiLSTM input); reuses an already loaded FieldStore if given."""
    src = ("source1",) if side == "s1" else ("source2", "source3")
    f = (store or FieldStore(split, src, country)).get(np.asarray(ids), ["core", "legal"])
    return [c + " | " + l if l else c for c, l in zip(f["core"], f["legal"])]


def encode_all(tok, strs):
    """Encode strings into padded character-id, piece-id and length arrays."""
    C = np.zeros((len(strs), MAXLEN), np.int16); S = np.zeros((len(strs), MAXLEN), np.int16)
    L = np.zeros(len(strs), np.int16)
    for i, s in enumerate(strs):
        c, sid = tok.encode(s, MAXLEN)
        n = len(c)
        if n:
            C[i, :n] = c; S[i, :n] = sid
        L[i] = max(n, 1)
    return C, S, L


class Encoder(nn.Module):
    """BiLSTM name encoder: char + sub-word embeddings -> BiLSTM -> pooled name vector."""
    def __init__(self, n_chars, n_pieces, dc=24, ds=32, h=64, dim=DIM):
        """Embedding tables, BiLSTM and projection layer."""
        super().__init__()
        self.ce = nn.Embedding(n_chars, dc, padding_idx=0)
        self.se = nn.Embedding(n_pieces, ds, padding_idx=0)
        self.lstm = nn.LSTM(dc + ds, h, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(4 * h, dim)

    def forward(self, C, S, L):
        """Embed -> packed BiLSTM -> masked max/mean pooling -> name vector."""
        x = torch.cat([self.ce(C), self.se(S)], -1)
        packed = nn.utils.rnn.pack_padded_sequence(x, L.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=C.shape[1])
        mask = (torch.arange(C.shape[1])[None, :] < L[:, None]).unsqueeze(-1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        mean = (out * mask).sum(1) / L[:, None].clamp(min=1)
        return torch.tanh(self.proj(torch.cat([mx, mean], -1)))


class PairModel(nn.Module):
    """Siamese matcher: one shared Encoder for both names plus a small scoring MLP."""
    def __init__(self, n_chars, n_pieces):
        """Shared name encoder plus the pair-scoring head."""
        super().__init__()
        self.enc = Encoder(n_chars, n_pieces)
        self.head = nn.Sequential(nn.Linear(4 * DIM, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def score(self, u, v):
        """Match logit from two name vectors using [u, v, |u - v|, u * v]."""
        return self.head(torch.cat([u, v, (u - v).abs(), u * v], -1)).squeeze(-1)

    def forward(self, a, b):
        """Encode both names and score the pair."""
        return self.score(self.enc(*a), self.enc(*b))


def _t(C, S, L, idx):
    """Slice a batch of encoded names, trimmed to its longest sequence."""
    idx = np.asarray(idx)
    Lb = L[idx].astype(np.int64); m = int(Lb.max())
    return (torch.from_numpy(C[idx, :m].astype(np.int64)), torch.from_numpy(S[idx, :m].astype(np.int64)), torch.from_numpy(Lb))


def build_pairs(n_rec=100_000, seed=0):
    """BiLSTM training pairs drawn only from records unused by LightGBM (no stacking leakage)."""
    rid, rs1 = gt_arrays()
    rng = np.random.default_rng(seed)
    out = []
    for c in ["India", "US"]:
        used = set()
        for name in ["train", "val"]:
            used |= set(pd.read_parquet(os.path.join(WORK, "ds", f"{name}_{c}.parquet"), columns=["rec"]).rec.unique().tolist())
        cand = load_cands("train", c, 5)
        free = np.setdiff1d(cand.rec.unique(), np.fromiter(used, np.int64, len(used)))
        pick = rng.choice(free, size=min(n_rec, len(free)), replace=False)
        d = cand[cand.rec.isin(pick)][["rec", "s1"]].copy()
        d["y"] = (lookup(rid, rs1, d.rec.to_numpy()) == d.s1.to_numpy()).astype(np.float32)
        d["country"] = c
        out.append(d)
        print(f"[{c}] free records {len(free):,} -> {len(pick):,} records, {len(d):,} pairs, pos {d.y.mean():.3f}", flush=True)
    return pd.concat(out, ignore_index=True)


def train(epochs=2, bs=1024, lr=2e-3, resume_from=None, seed=0):
    """Train the Siamese BiLSTM matcher; keep the checkpoint with the best held-out log-loss."""
    os.makedirs(NN, exist_ok=True)
    tok = SubwordCharTokenizer.load(os.path.join(NN, "tokenizer.json"))
    d = build_pairs(seed=seed)                                              # a new seed draws different free records
    ta, tb = [], []
    for c in ["India", "US"]:
        m = d.country == c
        ta += texts("train", c, d.s1[m].to_numpy(), "s1"); tb += texts("train", c, d.rec[m].to_numpy(), "rec")
    d = pd.concat([d[d.country == c] for c in ["India", "US"]], ignore_index=True)   # same order as ta/tb
    Ca, Sa, La = encode_all(tok, ta); Cb, Sb, Lb = encode_all(tok, tb)
    y = d.y.to_numpy()
    recs = d.rec.to_numpy(); hold = (recs % 20) == 0                        # 5 % of records held out for monitoring
    tr_idx, va_idx = np.flatnonzero(~hold), np.flatnonzero(hold)
    model = PairModel(tok.n_chars, tok.n_pieces)
    if resume_from:
        model.load_state_dict(torch.load(os.path.join(NN, f"{resume_from}.pt")))
        print(f"resumed from {resume_from}.pt", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(1)
    t0 = time.time(); best = 9.0
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr_idx); tot = 0.0
        for k in range(0, len(perm), bs):
            b = perm[k:k + bs]
            logit = model(_t(Ca, Sa, La, b), _t(Cb, Sb, Lb, b))
            loss = lossf(logit, torch.from_numpy(y[b]))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * len(b)
            if (k // bs) % 500 == 0:
                print(f"  ep{ep} step {k // bs:,}/{len(perm) // bs:,} loss {loss.item():.4f}  {time.time()-t0:.0f}s", flush=True)
        for g in opt.param_groups:
            g["lr"] *= 0.5
        model.eval(); P = []
        with torch.no_grad():
            for k in range(0, len(va_idx), 4096):
                b = va_idx[k:k + 4096]
                P.append(model(_t(Ca, Sa, La, b), _t(Cb, Sb, Lb, b)).numpy())
        p = 1 / (1 + np.exp(-np.concatenate(P))); yv = y[va_idx]
        ll = -np.mean(yv * np.log(p + 1e-7) + (1 - yv) * np.log(1 - p + 1e-7))
        from sklearn.metrics import roc_auc_score
        print(f"epoch {ep}: train loss {tot/len(perm):.4f} | held-out logloss {ll:.4f} AUC {roc_auc_score(yv, p):.5f}  ({time.time()-t0:.0f}s)", flush=True)
        if ll < best:
            best = ll; torch.save(model.state_dict(), os.path.join(NN, f"{NN_MODEL}.pt"))
    print("saved", os.path.join(NN, f"{NN_MODEL}.pt"))


def load_model():
    """Load the trained tokenizer and BiLSTM matcher."""
    tok = SubwordCharTokenizer.load(os.path.join(NN, "tokenizer.json"))
    m = PairModel(tok.n_chars, tok.n_pieces); m.load_state_dict(torch.load(os.path.join(NN, f"{NN_MODEL}.pt"))); m.eval()
    return tok, m


def embed(tok, model, strs, bs=4096):
    """Embed many names at once (length-sorted batches for speed)."""
    C, S, L = encode_all(tok, strs)
    out = np.zeros((len(strs), DIM), np.float16)
    order = np.argsort(L, kind="stable")                                   # length-bucketed batches = less padding
    with torch.no_grad():
        for k in range(0, len(order), bs):
            b = order[k:k + bs]
            out[b] = model.enc(*_t(C, S, L, b)).numpy().astype(np.float16)
    return out


def pair_features(tok, model, split, country, s1_ids, rec_ids, chunk=1_000_000, stores=(None, None)):
    """-> (n, 2) float32 [nn_logit, nn_cos] for the given candidate pairs."""
    us, ia = np.unique(s1_ids, return_inverse=True); ur, ib = np.unique(rec_ids, return_inverse=True)
    t0 = time.time()
    Ea = embed(tok, model, texts(split, country, us, "s1", stores[0])); Eb = embed(tok, model, texts(split, country, ur, "rec", stores[1]))
    print(f"  [{split}/{country}] embedded {len(us):,} S1 + {len(ur):,} record names  {time.time()-t0:.0f}s", flush=True)
    out = np.zeros((len(ia), 2), np.float32)
    with torch.no_grad():
        for k in range(0, len(ia), chunk):
            u = torch.from_numpy(Ea[ia[k:k + chunk]].astype(np.float32)); v = torch.from_numpy(Eb[ib[k:k + chunk]].astype(np.float32))
            out[k:k + chunk, 0] = model.score(u, v).numpy()
            out[k:k + chunk, 1] = torch.nn.functional.cosine_similarity(u, v).numpy()
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tokenizer":                    # BPE merges learned on TRAIN S1 names (core | legal)
        import pyarrow.parquet as pq
        os.makedirs(NN, exist_ok=True)
        s1 = pq.read_table(os.path.join(WORK, "norm", "train_source1.parquet"), columns=["core", "legal"]).to_pandas()
        tok = SubwordCharTokenizer.train((s1.core + " | " + s1.legal).tolist(), n_merges=3000, min_freq=5)
        tok.save(os.path.join(NN, "tokenizer.json"))
        print(f"tokenizer: {len(tok.merges)} merges, {tok.n_chars} chars, {tok.n_pieces} pieces")
    elif mode == "train":
        train()
    elif mode == "resume":                     # ER_NN_MODEL=model_r2 python nn_pair.py resume   (1 more epoch, new records)
        train(epochs=1, lr=1e-3, resume_from=os.environ.get("ER_NN_INIT", "model"), seed=7)
    elif mode == "ds":
        tok, model = load_model()
        for name in sys.argv[2:]:
            kind, c = name.split("_", 1)
            split = "test" if kind.startswith("pseudo") else "train"
            path = os.path.join(WORK, "ds", f"{name}.parquet")
            d = pd.read_parquet(path)
            F = pair_features(tok, model, split, c, d.s1.to_numpy(), d.rec.to_numpy())
            d["nn_logit"], d["nn_cos"] = F[:, 0], F[:, 1]
            d.to_parquet(path + ".tmp", index=False); os.replace(path + ".tmp", path)
            print(f"{name}: nn features added ({len(d):,} rows); mean logit pos {d.nn_logit[d.y == 1].mean():.2f} neg {d.nn_logit[d.y == 0].mean():.2f}", flush=True)
    elif mode == "test":
        tok, model = load_model()
        for c in sys.argv[2:]:
            cand = load_cands("test", c, 5)
            F = pair_features(tok, model, "test", c, cand.s1.to_numpy(), cand.rec.to_numpy())
            fn = f"test_{c}.npy" if NN_MODEL == "model" else f"test_{c}__{NN_MODEL}.npy"
            np.save(os.path.join(NN, fn), F)
            print(f"test/{c}: {len(F):,} pairs -> {os.path.join(NN, fn)}", flush=True)
