"""Decision rules on top of pair probabilities, compared with the official macro-F0.5.

1. threshold:  record -> argmax S1 if p >= tau
2. expected-F: record -> argmax S1 (if p >= floor); then for every S1 choose k (accept its top-k records) maximizing
               an approximation of expected F0.5:
                  k = 0 : P(no true match) = prod(1 - p_i)            (singleton credit)
                  k > 0 : E[TP_k] = sum_{i<=k} p_i,  E[|T|] = sum_i p_i / r_hat   (r_hat = blocking recall)
                          F ~= 1.25 * P * R / (0.25 * P + R) with P = E[TP_k]/k, R = E[TP_k]/E[|T|]
"""
import os, sys
import numpy as np
import pandas as pd
from common import WORK
from train_eval import DS, COUNTRIES, truth_for
from evaluate import macro_f05


def assign(rec, s1, p, floor=0.05):
    """Each record's most probable S1 (above a floor probability)."""
    d = pd.DataFrame({"rec": rec, "s1": s1, "p": p})
    d = d.sort_values(["rec", "p"], ascending=[True, False]).drop_duplicates("rec")
    return d[d.p >= floor]


def expected_f(d, r_hat=0.975, beta2=0.25):
    """d: assigned (rec, s1, p). Returns the subset to predict."""
    d = d.sort_values(["s1", "p"], ascending=[True, False])
    s1 = d.s1.to_numpy(); p = d.p.to_numpy()
    starts = np.flatnonzero(np.r_[True, s1[1:] != s1[:-1]])
    ends = np.r_[starts[1:], len(d)]
    keep = np.zeros(len(d), bool)
    for a, b in zip(starts, ends):
        pp = p[a:b]
        ET = pp.sum() / r_hat
        best_k, best_f = 0, float(np.prod(1 - pp)) * (1 - min(1.0, 0.0))
        tp = np.cumsum(pp)
        for k in range(1, len(pp) + 1):
            P = tp[k - 1] / k; R = min(1.0, tp[k - 1] / max(ET, 1e-9))
            f = (1 + beta2) * P * R / (beta2 * P + R) if P + R > 0 else 0.0
            if f > best_f:
                best_k, best_f = k, f
        keep[a:a + best_k] = True
    return d[keep]


def main(tag):
    """Compare the threshold rule with the expected-F0.5 rule on validation."""
    cols = ["rec", "s1"]
    val = pd.concat([pd.read_parquet(os.path.join(DS, f"val_{c}.parquet"), columns=cols).assign(country=c) for c in COUNTRIES], ignore_index=True)
    p = np.load(os.path.join(WORK, "models", f"val_pred_{tag}.npy"))
    s1_ids = np.concatenate([np.load(os.path.join(DS, f"val_s1_{c}.npy")) for c in COUNTRIES])
    ts1, trec = truth_for(s1_ids)
    d = assign(val.rec.to_numpy(), val.s1.to_numpy(), p)
    for tau in [0.6, 0.7, 0.75, 0.8]:
        x = d[d.p >= tau]
        print(f"threshold {tau}: {macro_f05(s1_ids, x.s1.to_numpy(), x.rec.to_numpy(), ts1, trec)['macro_F0.5']:.5f}")
    for r_hat in [0.95, 0.975, 1.0]:
        for floor in [0.2, 0.35, 0.5]:
            x = expected_f(d[d.p >= floor], r_hat=r_hat)
            r = macro_f05(s1_ids, x.s1.to_numpy(), x.rec.to_numpy(), ts1, trec)
            print(f"expected-F r_hat={r_hat} floor={floor}: {r['macro_F0.5']:.5f}  (singleton acc {r['singleton_acc']:.4f}, pair P {r['pair_precision']:.4f} R {r['pair_recall']:.4f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2")
