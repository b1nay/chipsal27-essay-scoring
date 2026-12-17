"""Fit chosen method on all training data and write predictions for eval (and test when present).
Thresholds are fitted on 5-fold OOF predictions of the training set.
Usage: python predict.py [method] [split]   (defaults: ens_classical eval)"""
import sys, os, zipfile, numpy as np, pandas as pd
import run_classical as rc
from common import oof_predict, fit_thr, apply_thr, qwk, RESULTS
from features import featurize

method = sys.argv[1] if len(sys.argv) > 1 else "ens_classical"
split = sys.argv[2] if len(sys.argv) > 2 else "eval"
target = rc.ev if split == "eval" else rc.te
fp = rc.METHODS[method]
y = rc.y; n = len(rc.tr)

# thresholds from OOF on train
oof = np.mean([oof_predict(fp, rc.idx, y, seed=s) for s in range(3)], axis=0)
thr = fit_thr(oof, y)
print("train OOF QWK rounded/thr (optimistic, thr fit on same OOF):",
      round(qwk(y, np.clip(np.rint(oof), 1, 10).astype(int)), 4), round(qwk(y, apply_thr(oof, thr)), 4))
print("thresholds:", np.round(thr, 2))

# append target rows to the module's frames so index-based models can see them
rc.tr = pd.concat([rc.tr, target.assign(label=-1)], ignore_index=True)
rc.F = pd.concat([rc.F, featurize(target.text, rc.LEX)], ignore_index=True)
pred = fp(np.arange(n), y, np.arange(n, len(rc.tr)))
lab = apply_thr(pred, thr).astype(int)

out = os.path.join(RESULTS, "..", "submissions", f"{split}_{method}")
os.makedirs(out, exist_ok=True)
pd.DataFrame({"id": target.id, "label": lab}).to_csv(f"{out}/predictions.csv", index=False)
with zipfile.ZipFile(f"{out}/submission.zip", "w") as z:
    z.write(f"{out}/predictions.csv", "predictions.csv")
print("label distribution:", np.bincount(lab, minlength=11)[1:].tolist())
print("written", os.path.abspath(out))
