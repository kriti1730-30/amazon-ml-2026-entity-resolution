"""Fill the learned token log-odds features (n_extra_llr_max/sum, n_missing_llr_max) in the saved datasets.

train pairs: 2-fold cross-fitting by record (LLR learned on the other half) -> no target leakage
val pairs:   LLR learned on all training pairs (same dictionary used at test time, saved to WORK/llr.json)
"""
import json, os
from multiprocessing import Pool
import numpy as np
import pandas as pd

from common import WORK
from dataset import fetch_fields
from llr import compute_diffs, fit_llr, llr_features

DS = os.path.join(WORK, "ds")
LLR_COLS = ["n_extra_llr_max", "n_extra_llr_sum", "n_missing_llr_max", "l_llr"]


def diffs_for(df, country, pool):
    """Added/removed name words and legal forms for every pair of a training table."""
    a = fetch_fields("train", country, df.s1.to_numpy(), ["source1"], ["core", "legal"])
    b = fetch_fields("train", country, df.rec.to_numpy(), ["source2", "source3"], ["core", "legal"])
    return compute_diffs(a["core"], b["core"], a["legal"], b["legal"], pool)


def main():
    """Fit the word log-odds with 2-fold cross-fitting (no label leakage), add them as features and
    save the full-data dictionary.
    """
    with Pool(6) as pool:
        tr = {c: pd.read_parquet(os.path.join(DS, f"train_{c}.parquet")) for c in ["India", "US"]}
        dtr = {c: diffs_for(tr[c], c, pool) for c in tr}
        all_d = [x for c in tr for x in dtr[c]]; all_y = np.concatenate([tr[c].y.to_numpy() for c in tr])
        fold = np.concatenate([(tr[c].rec.to_numpy() % 2) for c in tr])
        llr_all = fit_llr(all_d, all_y)
        llr_f = [fit_llr([d for d, f in zip(all_d, fold) if f != k], all_y[fold != k]) for k in (0, 1)]
        json.dump(llr_all, open(os.path.join(WORK, "llr.json"), "w"))
        s = sorted(llr_all.items(), key=lambda kv: kv[1])
        print("most sibling-like extra/missing words:", [(k, round(v, 2)) for k, v in s[:25]])
        print("most match-like:", [(k, round(v, 2)) for k, v in s[-15:]])
        off = 0
        for c in tr:
            d = dtr[c]; f = fold[off:off + len(d)]; off += len(d)
            cols = np.zeros((len(d), 4), np.float32)
            for k in (0, 1):
                idx = np.flatnonzero(f == k)
                for j, arr in enumerate(llr_features([d[i] for i in idx], llr_f[k])):
                    cols[idx, j] = arr
            for j, name in enumerate(LLR_COLS):
                tr[c][name] = cols[:, j]
            tr[c].to_parquet(os.path.join(DS, f"train_{c}.parquet"), index=False)
            v = pd.read_parquet(os.path.join(DS, f"val_{c}.parquet"))
            for name, arr in zip(LLR_COLS, llr_features(diffs_for(v, c, pool), llr_all)):
                v[name] = arr
            v.to_parquet(os.path.join(DS, f"val_{c}.parquet"), index=False)
            print(c, "done")


if __name__ == "__main__":
    main()
