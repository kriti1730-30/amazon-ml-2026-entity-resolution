"""v3 robustness layer: remove / rescale features whose train->test relationship is shifted.

Found by adversarial validation (val vs test pairs, AUC 0.98) and by cluster analysis:
  * In TEST, sibling distractors come with their own corroborating copies (72-86% of offset-shifted records have
    a same-number companion vs 9-14% in train). Graph-corroboration features learned "corroborated => true"
    and vouch for sibling clusters on test  ->  dropped.
  * Absolute counts (how many S1 share a token / name / address) scale with the size of the country's S1 table
    (test US has half the S1 of train US)  ->  expressed relative to the S1 table size.
"""
import numpy as np

DROP = ["sup_num", "sup_core", "sup_total", "s1_n0"]


def robustify(df, n_s1):
    """In place. n_s1 = number of S1 entities of the country these rows belong to."""
    L = np.log(n_s1)
    df["s1_name_cnt"] = df["s1_name_cnt"] / n_s1 * 1e6
    df["s1_addr_cnt"] = df["s1_addr_cnt"] / n_s1 * 1e6
    x = df["n_mindf_a"].to_numpy()
    df["n_mindf_a"] = np.where(x >= 0, np.log1p(np.expm1(np.maximum(x, 0)) / n_s1 * 1e6), -1).astype(np.float32)
    df["n_idf_extra"] = df["n_idf_extra"] / L
    df["n_idf_sum_a"] = df["n_idf_sum_a"] / L
    return df


def robust_feats(feats):
    """Remove the train/test-unstable graph features from a feature list."""
    return [f for f in feats if f not in DROP]
