"""Shared utilities: data loading, QWK, threshold optimisation, CV harness."""
import os, re, json, time
import numpy as np, pandas as pd
from collections import Counter
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

DATA = os.environ.get("NESA_DATA", os.path.expanduser("~/data"))
LABELS = list(range(1, 11))
SEED = 42


def load():
    tr = pd.read_csv(f"{DATA}/train.csv")
    ev = pd.read_csv(f"{DATA}/eval.csv")
    te = pd.read_csv(f"{DATA}/test.csv") if os.path.exists(f"{DATA}/test.csv") else None
    return tr, ev, te


_W = (np.subtract.outer(np.arange(10), np.arange(10)) ** 2) / 81.0


def qwk(y, p):
    """Fast QWK over fixed labels 1..10 (identical to sklearn cohen_kappa_score(..., labels=1..10, weights='quadratic'))."""
    y = np.asarray(y, int) - 1; p = np.asarray(p, int) - 1
    O = np.zeros((10, 10)); np.add.at(O, (y, p), 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    d = (_W * E).sum()
    return 1.0 - (_W * O).sum() / d if d else 0.0


# ---------- thresholds ----------
def apply_thr(x, thr):
    return 1 + np.searchsorted(np.sort(thr), x)  # thr: 9 cut points -> labels 1..10


def init_thr():
    return np.arange(1.5, 10.5, 1.0)


def fit_thr(pred, y, n_restarts=3):
    """Coordinate-descent search over 9 cut points maximising QWK."""
    best = init_thr().copy(); best_s = qwk(y, apply_thr(pred, best))
    rng = np.random.RandomState(0)
    for r in range(n_restarts):
        thr = best.copy() if r == 0 else np.sort(best + rng.normal(0, .3, 9))
        for _ in range(5):
            for i in range(9):
                lo = thr[i - 1] if i else pred.min() - 1
                hi = thr[i + 1] if i < 8 else pred.max() + 1
                cands = np.linspace(lo, hi, 41)[1:-1]
                scores = []
                for c in cands:
                    t = thr.copy(); t[i] = c
                    scores.append(qwk(y, apply_thr(pred, t)))
                thr[i] = cands[int(np.argmax(scores))]
        s = qwk(y, apply_thr(pred, thr))
        if s > best_s: best, best_s = thr.copy(), s
    return best


def to_labels(pred):
    return np.clip(np.rint(pred), 1, 10).astype(int)


# ---------- CV ----------
def oof_predict(fit_predict, X, y, n_splits=5, seed=SEED):
    """Single stratified K-fold OOF continuous predictions. fit_predict(Xtr,ytr,Xte)->pred."""
    oof = np.zeros(len(y))
    for tri, tei in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        oof[tei] = fit_predict(sub(X, tri), y[tri], sub(X, tei))
    return oof


def sub(X, idx):
    if isinstance(X, (list, tuple)) and not isinstance(X, np.ndarray):
        return [X[i] for i in idx]
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return X[idx]


def evaluate(name, fit_predict, X, y, n_splits=5, n_repeats=5, nested_thr=True, log=True):
    """Repeated stratified CV. Reports QWK of rounded predictions and of thresholds
    fitted on inner OOF predictions of the training fold only (no leakage).
    Returns dict with metrics and full OOF continuous predictions (per repeat)."""
    t0 = time.time()
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    q_round, q_thr, maes, maes_thr = [], [], [], []
    oofs = np.zeros((n_repeats, len(y)))
    for k, (tri, tei) in enumerate(rskf.split(np.zeros(len(y)), y)):
        r = k // n_splits
        p = fit_predict(sub(X, tri), y[tri], sub(X, tei))
        oofs[r, tei] = p
        q_round.append(qwk(y[tei], to_labels(p)))
        maes.append(mean_absolute_error(y[tei], to_labels(p)))
        if nested_thr:
            inner = oof_predict(fit_predict, sub(X, tri), y[tri], seed=SEED + k)
            thr = fit_thr(inner, y[tri])
            lab = apply_thr(p, thr)
            q_thr.append(qwk(y[tei], lab)); maes_thr.append(mean_absolute_error(y[tei], lab))
    # pooled OOF QWK per repeat (more stable than per-fold mean on 68-essay folds)
    pooled = [qwk(y, to_labels(oofs[r])) for r in range(n_repeats)]
    res = dict(method=name,
               qwk_round_fold=float(np.mean(q_round)), qwk_round_fold_sd=float(np.std(q_round)),
               qwk_round_pooled=float(np.mean(pooled)),
               mae_round=float(np.mean(maes)),
               qwk_thr_fold=float(np.mean(q_thr)) if q_thr else None,
               qwk_thr_fold_sd=float(np.std(q_thr)) if q_thr else None,
               mae_thr=float(np.mean(maes_thr)) if maes_thr else None,
               secs=round(time.time() - t0, 1))
    if log:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
        os.makedirs(RESULTS, exist_ok=True)
        with open(f"{RESULTS}/cv_results.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        np.save(f"{RESULTS}/oof_{name}.npy", oofs)
    return res, oofs


RESULTS = os.environ.get("NESA_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
