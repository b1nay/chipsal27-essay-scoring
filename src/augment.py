"""Augmentation experiments, all applied inside training folds only (nested CV via stack.run).
  pseudo_*  : eval essays (no labels) added with teacher-predicted scores (teacher fit on the fold).
  smote_*   : synthetic essays in feature space for scores >= 7 by interpolating pairs of same/adjacent-score essays.
  dup_*     : random oversampling of scores >= 8 with small feature jitter.
Usage: python augment.py name[,name...] [reps]"""
import sys, numpy as np, pandas as pd
import stack as S
from features import featurize
from features2 import featurize2
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import lightgbm as lgb

n = len(S.y)
S.F = pd.concat([S.F, pd.concat([featurize(S.ev.text, S.LEX), featurize2(S.ev.text)], axis=1)], ignore_index=True)
S.TEXT = pd.concat([S.TEXT, S.ev.text], ignore_index=True)
EVI = np.arange(n, n + len(S.ev))
C = S.COMPACT


def gpr_fit(X, yy):
    s = StandardScaler().fit(X); mu = yy.mean()
    k = ConstantKernel(1.0) * RBF(np.ones(X.shape[1]) * 3) + WhiteKernel(0.5)
    m = GaussianProcessRegressor(k, random_state=0).fit(s.transform(X), yy - mu)
    return lambda Xb: m.predict(s.transform(Xb)) + mu


def lgbm_fit(X, yy):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=4)
    m.fit(X, yy); return m.predict


FIT = {"gpr": gpr_fit, "lgbm": lgbm_fit}
COLS = {"gpr": C, "lgbm": S.BASE_COLS}


def teacher(a, ya, idx):
    return np.mean([S.BASES[t](a, ya, idx) for t in ["gpr_compact", "lgbm_base", "tfidf_all"]], axis=0)


def pseudo(model, rounds=1):
    def fp(a, ya, b):
        cols = COLS[model]; pe = teacher(a, ya, EVI)
        X = np.r_[S.F.iloc[a][cols].values, S.F.iloc[EVI][cols].values]; yy = np.r_[ya, pe]
        return FIT[model](X, yy)(S.F.iloc[b][cols].values)
    return fp


def smote(model, lo=7, per=3, seed=0):
    def fp(a, ya, b):
        cols = COLS[model]; rng = np.random.RandomState(seed)
        Xa = S.F.iloc[a][cols].values; hi = np.where(ya >= lo)[0]; Xs, ys = [], []
        for i in hi:
            nb = hi[np.abs(ya[hi] - ya[i]) <= 1]; nb = nb[nb != i]
            if not len(nb): continue
            for _ in range(per):
                j = rng.choice(nb); t = rng.rand()
                Xs.append(Xa[i] + t * (Xa[j] - Xa[i])); ys.append(ya[i] + t * (ya[j] - ya[i]))
        X = np.r_[Xa, np.array(Xs)] if Xs else Xa; yy = np.r_[ya, ys]
        return FIT[model](X, yy)(S.F.iloc[b][cols].values)
    return fp


def dup(model, lo=8, times=2, jitter=0.05, seed=0):
    def fp(a, ya, b):
        cols = COLS[model]; rng = np.random.RandomState(seed)
        Xa = S.F.iloc[a][cols].values; sd = Xa.std(0) + 1e-9; hi = np.where(ya >= lo)[0]
        Xs = np.concatenate([Xa[hi] + rng.normal(0, jitter, (len(hi), Xa.shape[1])) * sd for _ in range(times)])
        return FIT[model](np.r_[Xa, Xs], np.r_[ya, np.tile(ya[hi], times)])(S.F.iloc[b][cols].values)
    return fp


S.BASES.update({
    "gpr_plain": lambda a, ya, b: gpr_fit(S.F.iloc[a][C].values, ya)(S.F.iloc[b][C].values),
    "pseudo_gpr": pseudo("gpr"), "pseudo_lgbm": pseudo("lgbm"),
    "smote_gpr": smote("gpr"), "smote_lgbm": smote("lgbm"), "smote_gpr_lo6": smote("gpr", lo=6, per=2),
    "dup_gpr": dup("gpr"), "dup_lgbm": dup("lgbm"),
})
if __name__ == "__main__":
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for nm in sys.argv[1].split(","):
        if "+" in nm: S.run(nm.split("+"), reps, tag="stack_" + nm)
        else: S.run([nm], reps)
