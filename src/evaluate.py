"""Stage metrics.

  * macro_f05: the official metric (F0.5 per S1 entity, averaged over ALL S1 incl. singletons).
  * blocking_report: recall ceiling (pair recall), oracle macro-F0.5 given the candidates, reduction ratio,
    candidates per S1 / per record.
All ids are int64-encoded (common.id_to_int).
"""
import numpy as np
import pandas as pd


def per_entity_f05(n_pred, n_true, n_tp):
    """F0.5 of each S1 entity from its predicted / true / correct counts
    (no true match and no prediction = 1.0, the official singleton rule).
    """
    n_pred = np.asarray(n_pred, float); n_true = np.asarray(n_true, float); n_tp = np.asarray(n_tp, float)
    p = np.divide(n_tp, n_pred, out=np.zeros_like(n_tp), where=n_pred > 0)
    r = np.divide(n_tp, n_true, out=np.zeros_like(n_tp), where=n_true > 0)
    den = 0.25 * p + r
    f = np.divide(1.25 * p * r, den, out=np.zeros_like(den), where=den > 0)
    f = np.where((n_true == 0) & (n_pred == 0), 1.0, f)
    return f, p, r


def macro_f05(s1_ids, pred_s1, pred_rec, true_s1, true_rec, return_frame=False):
    """s1_ids: all S1 entities evaluated. pred_(s1,rec): predicted pairs; true_(s1,rec): true pairs."""
    s1_ids = np.asarray(s1_ids)
    P = pd.DataFrame({"s1": pred_s1, "rec": pred_rec}).drop_duplicates()
    T = pd.DataFrame({"s1": true_s1, "rec": true_rec})
    P = P[P.s1.isin(s1_ids)]; T = T[T.s1.isin(s1_ids)]
    tp = P.merge(T, on=["s1", "rec"])
    df = pd.DataFrame(index=pd.Index(s1_ids, name="s1"))
    df["n_pred"] = P.groupby("s1").size(); df["n_true"] = T.groupby("s1").size(); df["n_tp"] = tp.groupby("s1").size()
    df = df.fillna(0)
    df["f"], df["p"], df["r"] = per_entity_f05(df.n_pred, df.n_true, df.n_tp)
    sing = df.n_true == 0
    res = {
        "macro_F0.5": df.f.mean(),
        "macro_P(non-singleton, predicted)": df.p[(~sing) & (df.n_pred > 0)].mean(),
        "macro_R(non-singleton)": df.r[~sing].mean(),
        "singleton_acc": df.f[sing].mean() if sing.any() else np.nan,
        "F0.5_non_singleton": df.f[~sing].mean(),
        "pair_precision": len(tp) / max(len(P), 1),
        "pair_recall": len(tp) / max(len(T), 1),
        "n_s1": len(df), "singleton_rate": sing.mean(),
    }
    return (res, df) if return_frame else res


def blocking_report(s1_ids, cand_s1, cand_rec, true_s1, true_rec, n_records):
    """Recall ceiling & reduction ratio of a candidate set restricted to s1_ids."""
    s1_ids = np.asarray(s1_ids)
    C = pd.DataFrame({"s1": cand_s1, "rec": cand_rec}).drop_duplicates()
    C = C[C.s1.isin(s1_ids)]
    T = pd.DataFrame({"s1": true_s1, "rec": true_rec}); T = T[T.s1.isin(s1_ids)]
    hit = C.merge(T, on=["s1", "rec"])
    df = pd.DataFrame(index=pd.Index(s1_ids, name="s1"))
    df["n_true"] = T.groupby("s1").size(); df["n_tp"] = hit.groupby("s1").size(); df = df.fillna(0)
    f, _, _ = per_entity_f05(df.n_tp, df.n_true, df.n_tp)  # oracle: predict exactly the true pairs found
    return {
        "pair_recall(ceiling)": len(hit) / max(len(T), 1),
        "oracle_macro_F0.5": f.mean(),
        "cands_per_S1": len(C) / len(s1_ids),
        "reduction_ratio": 1 - len(C) / (len(s1_ids) * n_records),
        "n_pairs": len(C),
    }
