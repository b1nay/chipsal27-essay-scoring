"""Fit chosen bases on all training essays and write eval/test predictions.
Stacker weights and QWK cut points come from 3 seeds of 5-fold OOF predictions on train.
Usage: python predict_stack.py base1,base2,... [split] [tag]"""
import sys, os, zipfile, numpy as np, pandas as pd
import stack as S
from common import fit_thr, apply_thr, qwk, to_labels
from features import featurize
from features2 import featurize2

names = sys.argv[1].split(","); split = sys.argv[2] if len(sys.argv) > 2 else "eval"
tag = sys.argv[3] if len(sys.argv) > 3 else "stack"
target = S.ev if split == "eval" else S.te
y = S.y; n = len(y); idx = np.arange(n)
Z = np.mean([S.inner_oof(names, idx, y, 100 + s) for s in range(3)], axis=0)
f, w = S.fit_stacker(Z, y) if len(names) > 1 else ((lambda Zn: Zn[:, 0]), np.ones(1))
thr = fit_thr(f(Z), y)
print("weights", dict(zip(names, np.round(w, 3))), "\nthresholds", np.round(thr, 2))
print("train OOF QWK (thr fitted on same OOF, optimistic):", round(qwk(y, apply_thr(f(Z), thr)), 4))
# append target rows; embeddings already hold train, eval, test rows in that order
S.F = pd.concat([S.F, pd.concat([featurize(target.text, S.LEX), featurize2(target.text)], axis=1)], ignore_index=True)
S.TEXT = pd.concat([S.TEXT, target.text], ignore_index=True)
off = n if split == "eval" else n + len(S.ev)
for k in S.EMB:
    S.EMB[k] = np.r_[S.EMB[k][:n], S.EMB[k][off:off + len(target)]]
tidx = np.arange(n, n + len(target))
P = np.column_stack([S.BASES[b](idx, y, tidx) for b in names])
lab = apply_thr(f(P), thr).astype(int)
out = os.path.join(S.RESULTS, "..", "submissions", f"{split}_{tag}"); os.makedirs(out, exist_ok=True)
pd.DataFrame({"id": target.id, "label": lab}).to_csv(f"{out}/predictions.csv", index=False)
with zipfile.ZipFile(f"{out}/submission.zip", "w") as z: z.write(f"{out}/predictions.csv", "predictions.csv")
print("label distribution", np.bincount(lab, minlength=11)[1:].tolist(), "->", os.path.abspath(out))
