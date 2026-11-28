"""Where do we lose macro-F0.5? Decompose errors on the validation set and show examples (raw strings)."""
import os, sys
import numpy as np, pandas as pd
from common import WORK, gt_arrays, lookup, int_to_id
from train_eval import load, decide, truth_for, DS, COUNTRIES
from stage_metrics import raw_fields
from evaluate import macro_f05

tag = sys.argv[1] if len(sys.argv) > 1 else "v1"; tau = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
val = load("val"); p = np.load(os.path.join(WORK, "models", f"val_pred_{tag}.npy")); val["p"] = p
rid, rs1 = gt_arrays()
s1_ids = np.concatenate([np.load(os.path.join(DS, f"val_s1_{c}.npy")) for c in COUNTRIES])
ts1, trec = truth_for(s1_ids)
ps1, prec = decide(val, p, tau)
res, df = macro_f05(s1_ids, ps1, prec, ts1, trec, return_frame=True)
print({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
loss = 1 - df.f
sing = df.n_true == 0
print(f"F0.5 loss share: singletons with false match {loss[sing].sum()/loss.sum():.3f} | non-singletons {loss[~sing].sum()/loss.sum():.3f}")
# ---- categorize pairs
P = pd.DataFrame({"s1": ps1, "rec": prec}); P = P[P.s1.isin(s1_ids)]
P["true_s1"] = lookup(rid, rs1, P.rec.to_numpy())
fp = P[P.true_s1 != P.s1]
print(f"\nFalse positives: {len(fp)}  (record is a distractor: {(fp.true_s1 < 0).mean():.3f}, belongs to another S1: {(fp.true_s1 >= 0).mean():.3f})")
T = pd.DataFrame({"s1": ts1, "rec": trec})
cand = val[["s1", "rec", "p"]]
T = T.merge(cand, on=["s1", "rec"], how="left")
pred_set = set(zip(P.s1, P.rec))
T["pred"] = [(a, b) in pred_set for a, b in zip(T.s1, T.rec)]
fn = T[~T.pred]
best = val.sort_values(["rec", "p"], ascending=[True, False]).drop_duplicates("rec").set_index("rec")
fn_nc = fn.p.isna(); fn_low = fn.p.notna() & (fn.p < tau)
fn_other = fn.p.notna() & (fn.p >= tau)
print(f"False negatives: {len(fn)}  not in candidates {fn_nc.mean():.3f} | scored below tau {fn_low.mean():.3f} | lost to another S1 {fn_other.mean():.3f}")
print("FN below-tau probability quantiles:", fn[fn_low].p.quantile([.1, .25, .5, .75, .9]).round(3).tolist())
# examples
def show(pairs, title, n=12):
    """Print sample pairs (S1 vs record, raw text) for manual inspection."""
    print(f"\n==== {title} ====")
    pairs = pairs.sample(min(n, len(pairs)), random_state=0)
    a = raw_fields("train", pairs.s1.to_numpy(), ["source1"]); b = raw_fields("train", pairs.rec.to_numpy(), ["source2", "source3"])
    for (_, r), (_, x), (_, y) in zip(pairs.iterrows(), a.iterrows(), b.iterrows()):
        pv = r.get("p", np.nan)
        print(f"  p={pv:.3f}  S1: {x['name']!r} | {x['addr']!r}\n           {int_to_id(r.rec)[:2]}: {y['name']!r} | {y['addr']!r}")
fpx = fp.merge(cand, on=["s1", "rec"])
show(fpx[fpx.true_s1 < 0], "FALSE POSITIVE: distractor matched")
show(fpx[fpx.true_s1 >= 0], "FALSE POSITIVE: record of another S1")
show(fn[fn_low], "FALSE NEGATIVE: scored below tau")
