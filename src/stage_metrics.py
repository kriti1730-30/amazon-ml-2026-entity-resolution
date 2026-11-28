"""Stage-1 (cleaning) metric: does normalization make true pairs and hard negatives more separable?

For the validation candidate pairs (positives vs. the hard negatives produced by blocking) we compare the same
similarity function on RAW strings vs NORMALIZED fields:
  AUC(sim)          ranking quality of one similarity alone
  exact-match rate  share of true pairs whose names are identical (raw lowercase vs normalized core)
"""
import os
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from rapidfuzz import fuzz
from sklearn.metrics import roc_auc_score

from common import raw_table, id_to_int, WORK
from train_eval import load


def raw_fields(split, ids, sources):
    """Original (un-normalised) name and address of the given ids."""
    ids = np.asarray(ids); uniq = np.unique(ids); tabs = []
    for s in sources:
        t = raw_table(split, s)
        iid = id_to_int(t["entity_id"])
        m = np.isin(iid, uniq)
        tabs.append(pd.DataFrame({"id": iid[m], "name": np.array(t["business_name"].to_pylist(), dtype=object)[m],
                                  "addr": np.array(t["business_address"].to_pylist(), dtype=object)[m]}))
    d = pd.concat(tabs).set_index("id")
    return d.reindex(ids)


def main(n=300_000):
    """Compare a fuzzy-matching baseline with the model on a validation sample."""
    val = load("val").sample(n, random_state=0)
    a = raw_fields("train", val.s1.to_numpy(), ["source1"])
    b = raw_fields("train", val.rec.to_numpy(), ["source2", "source3"])
    y = val.y.to_numpy()
    rn = np.array([fuzz.token_set_ratio(x.lower(), z.lower()) for x, z in zip(a.name, b.name)])
    ra = np.array([fuzz.token_set_ratio(x.lower(), z.lower()) for x, z in zip(a.addr, b.addr)])
    rows = [("name token-set ratio", roc_auc_score(y, rn), roc_auc_score(y, val.n_tset)),
            ("address token-set ratio", roc_auc_score(y, ra), roc_auc_score(y, val.a_tset)),
            ("name+address (mean)", roc_auc_score(y, rn + ra), roc_auc_score(y, val.n_tset + val.a_tset))]
    print(pd.DataFrame(rows, columns=["similarity", "AUC raw", "AUC normalized"]).round(4).to_string(index=False))
    pos = y == 1
    print(f"true pairs with identical names: raw(lowercase) {np.mean(a.name[pos].str.lower().values == b.name[pos].str.lower().values):.3f}"
          f" -> normalized core {val.n_core_eq[pos].mean():.3f}")
    print(f"true pairs with identical house-number sets: {np.mean(val.num_jacc[pos] == 1):.3f}; hard negatives: {np.mean(val.num_jacc[~pos] == 1):.3f}")


if __name__ == "__main__":
    main()
