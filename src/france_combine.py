"""France consensus decisions (no French labels exist, so changes need two independent votes + generator guard rails).

Start from the France base model (v6b, self-trained on French pseudo-labels). A band decision is changed only when
  * the DistilBERT stage-2 (v15f: LightGBM + ESIM + DistilBERT + record context, fitted on US/India) AND
  * a French-aware cross-encoder (CamemBERT specialist trained with French pseudo-labels, --ce camfr)
agree, and never against two label-free generator facts measured on the test set:
  (1) keep exact-house-number (or number-less) matches whose name differs from the S1 only by benign French noise words
      (fils/cie/groupe/services/developpement/associes/france...: they sit at the exact number like true copies)
  (2) never add a same-name match at a sibling-shifted house number (French siblings come in same-name clusters).
  (3) never add a match whose name is a single non-benign word swap (French word-substitution siblings).

  python france_combine.py <tag> [--ce camfr] [--thr 0.5] [--tau 0.7] [--base-ui v15]
    -> WORK/scored/<tag>_{India,US,France}.parquet  (India/US copied from --base-ui)
"""
import argparse, os, shutil
import numpy as np
import pandas as pd

from common import WORK
from dataset import record_keys
from features import FieldStore, SIB_DELTAS

CE = os.path.join(WORK, "ce"); SC = os.path.join(WORK, "scored")
BENIGN = set("fils cie groupe services service developpement associes france frs center svc".split())


def main(a):
    """Change a French decision only when the stage-2 model and CamemBERT agree,
    subject to three label-free guard rails.
    """
    c = "France"
    p0 = pd.read_parquet(os.path.join(SC, f"{a.p0}.parquet"))
    p1 = pd.read_parquet(os.path.join(SC, f"{a.p1}.parquet"))
    assert (p0.rec.to_numpy() == p1.rec.to_numpy()).all()
    t = pd.read_parquet(os.path.join(CE, "test_France.parquet"), columns=["row", "s1", "rec"])
    ce = 1 / (1 + np.exp(-np.load(os.path.join(CE, f"test_France__{a.ce}.npy"))))
    rows = t.row.to_numpy()
    q0, q1 = p0.p.to_numpy()[rows], p1.p.to_numpy()[rows]
    rk = record_keys("test", c, ["source2", "source3"]).set_index("id"); sk = record_keys("test", c, ["source1"]).set_index("id")
    fb = rk.fnum.reindex(t.rec).to_numpy(); fa = sk.fnum.reindex(t.s1).to_numpy(); ok = (fa >= 0) & (fb >= 0)
    exact = ok & (fa == fb); shifted = ok & np.isin(fb - fa, list(SIB_DELTAS))
    A = FieldStore("test", ("source1",), c).get(t.s1.to_numpy(), ["core"])["core"]
    B = FieldStore("test", ("source2", "source3"), c).get(t.rec.to_numpy(), ["core"])["core"]
    same = np.array([set(x.split()) == set(y.split()) for x, y in zip(A, B)])
    def benign_only(x, y):
        """True if the record only adds harmless French noise words (fils, groupe, services, ...)."""
        X, Y = set(x.split()), set(y.split()); add = Y - X
        return bool(add) and add <= BENIGN and len(X - Y) <= 1
    benign = np.array([benign_only(x, y) for x, y in zip(A, B)])
    def swap_nonbenign(x, y):
        """True if exactly one word was swapped for a non-noise word (sibling pattern)."""
        X, Y = set(x.split()), set(y.split()); add, drop = Y - X, X - Y
        return len(add) == 1 and len(drop) == 1 and not (add <= BENIGN)
    swap = np.array([swap_nonbenign(x, y) for x, y in zip(A, B)])
    agree_up = (q1 >= a.tau) & (ce >= a.thr)
    if a.bold:                                    # also: French specialist very confident + stage-2 moderately agrees
        agree_up |= (ce >= 0.95) & (q1 >= 0.4)
    up = agree_up & (q0 < a.tau) & ~(shifted & same) & ~swap   # (3) no non-benign word-swap adds
    nonum = (fb < 0) | (fa < 0)
    protect = (exact | nonum) & benign            # benign French noise suffix at the exact number or with no number
    agree_down = (q1 < a.tau) & (ce < a.thr)
    if a.bold:
        agree_down |= (ce < 0.05) & (q1 < 0.9)
    down = agree_down & (q0 >= a.tau) & ~protect
    p = p0.p.to_numpy().copy()
    p[rows[up]] = np.maximum(q0, q1)[up]
    p[rows[down]] = np.minimum(q0, q1)[down]
    out = p0.copy(); out["p"] = p.astype(np.float32)
    out.to_parquet(os.path.join(SC, f"{a.tag}_France.parquet"), index=False)
    for u in ["India", "US"]:
        shutil.copy(os.path.join(SC, f"{a.base_ui}_{u}.parquet"), os.path.join(SC, f"{a.tag}_{u}.parquet"))
    blocked_up = ((q1 >= a.tau) & (ce >= a.thr) & (q0 < a.tau) & shifted & same).sum()
    blocked_down = ((q1 < a.tau) & (ce < a.thr) & (q0 >= a.tau) & protect).sum()
    only_s2_up = ((q1 >= a.tau) & (q0 < a.tau)).sum(); only_s2_down = ((q1 < a.tau) & (q0 >= a.tau)).sum()
    print(f"France band {len(t):,}: stage-2 alone would raise {only_s2_up:,} / lower {only_s2_down:,}; "
          f"with {a.ce} consensus + guard rails: raised {up.sum():,}, lowered {down.sum():,} "
          f"(guard rails blocked {blocked_up:,} shifted same-name raises, {blocked_down:,} benign-suffix drops)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--ce", default="camfr"); ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.7); ap.add_argument("--base-ui", default="v15")
    ap.add_argument("--bold", action="store_true", help="also act on very confident CamemBERT votes")
    ap.add_argument("--p0", default="v6b_France", help="France base-model scores (scored/<p0>.parquet)")
    ap.add_argument("--p1", default="v15f_France", help="stage-2 scores for France (scored/<p1>.parquet)")
    main(ap.parse_args())
