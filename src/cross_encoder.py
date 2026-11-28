"""Stage-2 cross-encoder: reads the S1 record and the S2/S3 record JOINTLY (attention across both), trained on the
uncertain band exported by ce_prep.py. Its logit is combined with LightGBM's in stage2.py.

Two back-ends:
  --arch esim : attention BiLSTM trained from scratch (ESIM-style soft alignment) on the subword-aware character
                tokenizer (subword.py) over normalized "core | legal || address". No pretrained weights, runs on CPU/GPU.
  --arch hf   : fine-tunes a pretrained transformer (Hugging Face AutoModelForSequenceClassification, 1 logit) on raw
                "name ; address" text pairs. Only MIT / Apache-2.0 checkpoints <= 8B parameters are allowed by the rules
                (verify the licence of the chosen --model before use). Uses all visible GPUs (DataParallel) + fp16.

usage:
  python cross_encoder.py train --arch esim [--epochs 2]
  python cross_encoder.py train --arch hf --model <checkpoint> [--epochs 2 --bs 256 --lr 3e-5 --maxlen 128]
  python cross_encoder.py score --arch esim|hf [--model ...]      # -> WORK/ce/{val,test_<c>}__<arch>.npy
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import WORK

CE = os.path.join(WORK, "ce")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ ESIM (from scratch)
class ESIM(nn.Module):
    """ESIM attention cross-encoder trained from scratch: BiLSTM encoding, cross-attention,
    comparison and pooling.
    """
    def __init__(self, n_chars, n_pieces, dc=24, ds=32, h=96):
        """Embeddings, BiLSTM encoder, comparison layer and classifier head."""
        super().__init__()
        self.ce = nn.Embedding(n_chars, dc, padding_idx=0); self.se = nn.Embedding(n_pieces, ds, padding_idx=0)
        self.enc = nn.LSTM(dc + ds, h, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(nn.Linear(8 * h, h), nn.ReLU())
        self.comp = nn.LSTM(h, h, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(8 * h, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def _enc(self, C, S, L):
        """Contextual BiLSTM encoding of one side (packed)."""
        x = torch.cat([self.ce(C), self.se(S)], -1)
        p = nn.utils.rnn.pack_padded_sequence(x, L.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.enc(p)
        return nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=C.shape[1])[0]

    @staticmethod
    def _pool(o, mask):
        """Masked max + mean pooling over the sequence."""
        mx = o.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        mean = (o * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([mx, mean], -1)

    def forward(self, a, b):
        """Soft-align both texts with attention, compare them and output the match logit."""
        (Ca, Sa, La), (Cb, Sb, Lb) = a, b
        A, B = self._enc(Ca, Sa, La), self._enc(Cb, Sb, Lb)
        ma = torch.arange(Ca.shape[1], device=Ca.device)[None] < La[:, None].to(Ca.device)
        mb = torch.arange(Cb.shape[1], device=Cb.device)[None] < Lb[:, None].to(Cb.device)
        e = torch.bmm(A, B.transpose(1, 2))                                          # soft alignment (attention)
        a_t = torch.bmm(torch.softmax(e.masked_fill(~mb[:, None, :], -1e4), 2), B)
        b_t = torch.bmm(torch.softmax(e.masked_fill(~ma[:, :, None], -1e4), 1).transpose(1, 2), A)
        fa = self.proj(torch.cat([A, a_t, A - a_t, A * a_t], -1)); fb = self.proj(torch.cat([B, b_t, B - b_t, B * b_t], -1))
        va, _ = self.comp(fa); vb, _ = self.comp(fb)
        return self.head(torch.cat([self._pool(va, ma), self._pool(vb, mb)], -1)).squeeze(-1)


def esim_batches(df, tok, maxlen=128):
    """Encode both sides of every pair with the sub-word character tokenizer."""
    from nn_pair import encode_all
    import nn_pair
    nn_pair.MAXLEN = maxlen
    return encode_all(tok, df.a_norm.tolist()), encode_all(tok, df.b_norm.tolist())


def _tt(E, idx):
    """Slice an encoded batch, trim it to its longest sequence and move it to the device."""
    C, S, L = E
    Lb = L[idx].astype(np.int64); m = int(Lb.max())
    return (torch.from_numpy(C[idx, :m].astype(np.int64)).to(DEV), torch.from_numpy(S[idx, :m].astype(np.int64)).to(DEV),
            torch.from_numpy(Lb))


# ------------------------------------------------------------------ HF transformer (pretrained)
def hf_texts(df):
    """'name ; address' strings of both sides (transformer input format)."""
    return (df.a_name.str.cat(df.a_addr, sep=" ; ")).tolist(), (df.b_name.str.cat(df.b_addr, sep=" ; ")).tolist()


def train(args):
    """Train / fine-tune a cross-encoder (mixed precision, one-cycle LR, 5 % held-out);
    keeps the best checkpoint.
    """
    df = pd.read_parquet(os.path.join(CE, args.train_file))
    if args.band_only:
        df = df[df.band].reset_index(drop=True)
    y = df.y.to_numpy().astype(np.float32)
    hold = (df.rec.to_numpy() % 20) == 0
    tr, va = np.flatnonzero(~hold), np.flatnonzero(hold)
    print(f"train pairs {len(tr):,} (pos {y[tr].mean():.3f}, band share {df.band[tr].mean():.3f}) | held-out {len(va):,} | device {DEV}, GPUs {torch.cuda.device_count()}", flush=True)
    lossf = nn.BCEWithLogitsLoss()
    if args.arch == "esim":
        from subword import SubwordCharTokenizer
        tok = SubwordCharTokenizer.load(os.path.join(WORK, "nn", "tokenizer.json"))
        EA, EB = esim_batches(df, tok, args.maxlen)
        model = ESIM(tok.n_chars, tok.n_pieces, h=args.hidden)
        if args.resume:
            model.load_state_dict(torch.load(os.path.join(CE, f"ce_{args.resume}.pt"), map_location="cpu"))
            print(f"resumed from ce_{args.resume}.pt", flush=True)
        model = model.to(DEV)
        fwd = lambda idx: model(_tt(EA, idx), _tt(EB, idx))
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
        if args.resume:                                      # continue fine-tuning from a saved checkpoint (e.g. epoch 3)
            model.load_state_dict(torch.load(os.path.join(CE, f"ce_{args.resume}.pt"), map_location="cpu"))
            print(f"resumed from ce_{args.resume}.pt", flush=True)
        model = model.to(DEV)
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        ta, tb = hf_texts(df)

        def fwd(idx):
            """Tokenise a batch of text pairs and return the transformer's match logits (fp16 on GPU)."""
            enc = tok([ta[i] for i in idx], [tb[i] for i in idx], truncation=True, max_length=args.maxlen, padding=True, return_tensors="pt")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                return model(**{k: v.to(DEV) for k, v in enc.items()}).logits.squeeze(-1).float()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(tr) // args.bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV.type == "cuda" and args.arch == "hf"))
    rng = np.random.default_rng(args.seed); t0 = time.time(); best = 9.0; tag = args.tag or args.arch
    import json
    json.dump({"arch": args.arch, "model": args.model, "hidden": args.hidden, "maxlen": args.maxlen},
              open(os.path.join(CE, f"ce_{tag}.json"), "w"))
    for ep in range(args.epochs):
        model.train(); perm = rng.permutation(tr)
        for k in range(0, len(perm), args.bs):
            idx = perm[k:k + args.bs]
            loss = lossf(fwd(idx), torch.from_numpy(y[idx]).to(DEV))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            if (k // args.bs) % 200 == 0:
                print(f"  ep{ep} step {k // args.bs:,}/{len(perm) // args.bs:,} loss {loss.item():.4f}  {time.time()-t0:.0f}s", flush=True)
        model.eval(); P = []
        with torch.no_grad():
            for k in range(0, len(va), 1024):
                P.append(fwd(va[k:k + 1024]).float().cpu().numpy())
        p = 1 / (1 + np.exp(-np.concatenate(P))); yv = y[va]
        ll = -np.mean(yv * np.log(p + 1e-7) + (1 - yv) * np.log(1 - p + 1e-7))
        from sklearn.metrics import roc_auc_score
        print(f"epoch {ep}: held-out logloss {ll:.4f} AUC {roc_auc_score(yv, p):.5f} (band-only AUC {roc_auc_score(yv[df.band.to_numpy()[va]], p[df.band.to_numpy()[va]]):.5f})  {time.time()-t0:.0f}s", flush=True)
        if ll < best:
            best = ll
            sd = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(sd, os.path.join(CE, f"ce_{tag}.pt"))
    print("saved", os.path.join(CE, f"ce_{tag}.pt"), flush=True)


def score(args):
    """Score pair files with a trained cross-encoder -> one logit per pair (.npy);
    length-sorted batches avoid padding.
    """
    files = args.files.split(",") if args.files else ["val"] + [f"test_{c}" for c in ["India", "US", "France"]]
    if args.arch == "esim":
        from subword import SubwordCharTokenizer
        tok = SubwordCharTokenizer.load(os.path.join(WORK, "nn", "tokenizer.json"))
        import json
        tg = args.tag or "esim"
        meta = json.load(open(os.path.join(CE, f"ce_{tg}.json"))); args.maxlen = meta["maxlen"]
        model = ESIM(tok.n_chars, tok.n_pieces, h=meta["hidden"]); model.load_state_dict(torch.load(os.path.join(CE, f"ce_{tg}.pt"), map_location="cpu"))
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
        model.load_state_dict(torch.load(os.path.join(CE, f"ce_{args.tag or 'hf'}.pt"), map_location="cpu"))
    model = model.to(DEV).eval()
    if args.arch == "hf" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    for name in files:
        path = os.path.join(CE, f"{name}.parquet")
        if not os.path.exists(path):
            continue
        df = pd.read_parquet(path); t0 = time.time(); out = np.zeros(len(df), np.float32)
        if args.arch == "esim":
            EA, EB = esim_batches(df, tok, args.maxlen)
            order = np.argsort(EA[2] + EB[2], kind="stable")
            with torch.no_grad():
                for k in range(0, len(order), 2048):
                    idx = order[k:k + 2048]
                    out[idx] = model(_tt(EA, idx), _tt(EB, idx)).float().cpu().numpy()
        else:
            ta, tb = hf_texts(df)
            order = np.argsort([len(x) + len(y) for x, y in zip(ta, tb)], kind="stable")   # similar lengths -> less padding
            with torch.no_grad():
                for k in range(0, len(df), 1024):
                    idx = order[k:k + 1024]
                    enc = tok([ta[i] for i in idx], [tb[i] for i in idx], truncation=True, max_length=args.maxlen, padding=True, return_tensors="pt")
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
                        out[idx] = model(**{kk: v.to(DEV) for kk, v in enc.items()}).logits.squeeze(-1).float().cpu().numpy()
                    if (k // 1024) % 500 == 0:
                        print(f"  {name}: {k:,}/{len(df):,}  {time.time()-t0:.0f}s", flush=True)
        np.save(os.path.join(CE, f"{name}__{args.tag or args.arch}.npy"), out)
        print(f"scored {name}: {len(df):,} pairs  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "score"])
    ap.add_argument("--arch", choices=["esim", "hf"], default="esim")
    ap.add_argument("--model", default=None, help="HF checkpoint (MIT/Apache-2.0 only)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=96, help="ESIM LSTM hidden size")
    ap.add_argument("--band-only", action="store_true", help="train only on band pairs (hard cases)")
    ap.add_argument("--files", default=None, help="score only these, e.g. val or test_India,test_US")
    ap.add_argument("--tag", default=None, help="checkpoint / output name (default = arch), e.g. esim2")
    ap.add_argument("--resume", default=None, help="ESIM: continue training from ce_<resume>.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-file", default="train.parquet", help="e.g. train_fr.parquet (US/India + French pseudo pairs)")
    a = ap.parse_args()
    if a.arch == "hf" and a.lr > 1e-3:
        a.lr = 3e-5                                         # sensible default for fine-tuning a pretrained transformer
    torch.set_num_threads(12)
    train(a) if a.mode == "train" else score(a)
