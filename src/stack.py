"""Stacked ensemble with fully nested CV.
Outer: 5x repeated stratified 5-fold. For each outer training part, base models produce inner
5-fold OOF predictions -> a non-negative linear stacker is fitted on them -> QWK cut points are
fitted on the stacker's inner predictions -> bases refit on the full outer training part, stacked,
cut, and scored on the held-out fold. No held-out label is ever seen.
Usage: python stack.py [--bases a,b,c] [--tag name]"""
import os, sys, json, time, argparse, warnings, numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import mean_absolute_error
from common import load, qwk, fit_thr, apply_thr, to_labels, RESULTS, SEED
from features import Lexicon, featurize
from features2 import featurize2
from features3 import featurize3
warnings.filterwarnings("ignore")

tr, ev, te = load()
alltexts = pd.concat([tr.text, ev.text] + ([te.text] if te is not None else []))
LEX = Lexicon(alltexts)
TEXT = tr.text.reset_index(drop=True)
F = pd.concat([featurize(tr.text, LEX), featurize2(tr.text), featurize3(tr.text)], axis=1)
y = tr.label.values
BASE_COLS = [c for c in featurize(tr.text[:1], LEX).columns]
ALL = list(F.columns)  # redefined below to exclude features3
ALL = [c for c in ALL if c not in featurize3(tr.text[:1]).columns]
LEN = ["log_words", "log_chars", "log_types", "log_sent"]
COMPACT = LEN + ["log_n_correct", "log_n_correct_types", "log_compressed", "spell_err", "spell_err_types",
                 "dev_ratio", "avg_wlen", "lex20", "hapax", "n_connective_types", "purna", "space_before_purna",
                 "words_per_sent", "rep_trigram", "latin"]


def ridge(cols, alpha=10.0):
    def fp(a, ya, b):
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(F.iloc[a][cols], ya)
        return m.predict(F.iloc[b][cols])
    return fp


def svr(cols, C=3.0, eps=0.3):
    def fp(a, ya, b):
        m = make_pipeline(StandardScaler(), SVR(C=C, epsilon=eps)).fit(F.iloc[a][cols], ya)
        return m.predict(F.iloc[b][cols])
    return fp


def gpr(cols):
    def fp(a, ya, b):
        s = StandardScaler().fit(F.iloc[a][cols]); mu = ya.mean()
        k = ConstantKernel(1.0) * RBF(length_scale=np.ones(len(cols)) * 3) + WhiteKernel(0.5)
        m = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=0)
        m.fit(s.transform(F.iloc[a][cols]), ya - mu)
        return m.predict(s.transform(F.iloc[b][cols])) + mu
    return fp


def lgbm(cols, seed=0):
    import lightgbm as lgb
    def fp(a, ya, b):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                              verbose=-1, random_state=seed, n_jobs=4).fit(F.iloc[a][cols], ya)
        return m.predict(F.iloc[b][cols])
    return fp


def catb(cols):
    from catboost import CatBoostRegressor
    def fp(a, ya, b):
        m = CatBoostRegressor(iterations=500, depth=4, learning_rate=0.03, l2_leaf_reg=5, verbose=0,
                              random_seed=0, thread_count=4).fit(F.iloc[a][cols], ya)
        return m.predict(F.iloc[b][cols])
    return fp


def extra(cols):
    def fp(a, ya, b):
        m = ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.5, n_jobs=4, random_state=0)
        return m.fit(F.iloc[a][cols], ya).predict(F.iloc[b][cols])
    return fp


def ordinal(cols, C=0.3):
    """Cumulative-link style: one logistic model per threshold k (y>k); score = 1 + sum P(y>k)."""
    def fp(a, ya, b):
        s = StandardScaler().fit(F.iloc[a][cols]); Xa = s.transform(F.iloc[a][cols]); Xb = s.transform(F.iloc[b][cols])
        out = np.ones(len(b))
        for k in range(1, 10):
            t = (ya > k).astype(int)
            if t.min() == t.max(): out += t[0]; continue
            out += LogisticRegression(C=C, max_iter=2000).fit(Xa, t).predict_proba(Xb)[:, 1]
        return out
    return fp


def tfidf_feats(cols, alpha=1.0, w=0.3):
    def fp(a, ya, b):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2, max_features=200000)
        Xa = v.fit_transform(TEXT.iloc[a]); Xb = v.transform(TEXT.iloc[b])
        s = StandardScaler().fit(F.iloc[a][cols])
        Xa = hstack([Xa, csr_matrix(w * s.transform(F.iloc[a][cols]))]).tocsr()
        Xb = hstack([Xb, csr_matrix(w * s.transform(F.iloc[b][cols]))]).tocsr()
        mu = ya.mean()
        return Ridge(alpha=alpha).fit(Xa, ya - mu).predict(Xb) + mu
    return fp


EMB = {}
for _n in ["labse", "labse_mean", "xlmr", "qwen3emb", "embgemma"]:
    _p = f"{RESULTS}/emb_{_n}.npy"
    if os.path.exists(_p): EMB[_n] = np.load(_p)  # rows: train, eval, (test)


def emb_ridge(name, alpha=300.0, wf=1.0, cols=None, kind="ridge"):
    cols = cols or ALL
    def fp(a, ya, b):
        E = EMB[name]; se = StandardScaler().fit(E[a]); s = StandardScaler().fit(F.iloc[a][cols])
        mk = lambda i: np.c_[se.transform(E[i]), wf * s.transform(F.iloc[i][cols])]
        m = Ridge(alpha) if kind == "ridge" else SVR(C=3.0, epsilon=0.3)
        mu = ya.mean(); m.fit(mk(a), ya - mu)
        return m.predict(mk(b)) + mu
    return fp


BASES = {
    "ridge_base": ridge(BASE_COLS), "ridge_all": ridge(ALL), "ridge_compact": ridge(COMPACT, 3.0),
    "svr_all": svr(ALL), "svr_compact": svr(COMPACT),
    "gpr_compact": gpr(COMPACT),
    "lgbm_base": lgbm(BASE_COLS), "lgbm_all": lgbm(ALL),
    "cat_all": catb(ALL), "et_all": extra(ALL),
    "ord_all": ordinal(ALL), "ord_compact": ordinal(COMPACT, 1.0),
    "tfidf_all": tfidf_feats(ALL),
}
def weighted(make, cols, power=0.5):
    def fp(a, ya, b):
        cnt = np.bincount(ya, minlength=11); w = (cnt.max() / np.maximum(cnt[ya], 1)) ** power
        m = make(); last = m.steps[-1][0] if hasattr(m, "steps") else None
        kw = {f"{last}__sample_weight": w} if last else {"sample_weight": w}
        return m.fit(F.iloc[a][cols], ya, **kw).predict(F.iloc[b][cols])
    return fp


def high_gate(cols, emb=None, C=0.3):
    """GPR base + learned upward correction: P(y>=8) from logistic on feats(+emb) times mean gap."""
    base = gpr(COMPACT)
    def fp(a, ya, b):
        from sklearn.model_selection import KFold
        def X(i):
            return F.iloc[i][cols].values if emb is None else np.c_[F.iloc[i][cols].values, EMB[emb][i]]
        s = StandardScaler().fit(X(a)); t = (ya >= 8).astype(int)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(s.transform(X(a)), t)
        p = clf.predict_proba(s.transform(X(b)))[:, 1]
        return base(a, ya, b) + 1.5 * p
    return fp


RICH = ["syl_mean", "polysyl", "topic_types", "topic_density", "has_conclusion", "log_paras", "tatsam", "sent_cv",
        "log_mtld", "agree_err_rate"]
RICH_SMALL = ["syl_mean", "topic_types", "has_conclusion"]
F3COLS = list(featurize3(tr.text[:1]).columns)
ALL_OLD = [c for c in ALL if c not in F3COLS]
ALL_RICH = ALL_OLD + [c for c in F3COLS if c != "title_line"]


def topic_sim(base_cols, hi=7):
    """GPR on base_cols + fold-internal cosine similarity to centroid of high-scoring training essays."""
    from sklearn.feature_extraction.text import TfidfVectorizer as TV
    def fp(a, ya, b):
        v = TV(analyzer="word", token_pattern=r"[\u0900-\u097F\u200c\u200d]+", sublinear_tf=True, min_df=2)
        Xa = v.fit_transform(TEXT.iloc[a]); Xb = v.transform(TEXT.iloc[b])
        cen = np.asarray(Xa[ya >= hi].mean(0)).ravel(); cen /= np.linalg.norm(cen) + 1e-9
        lo = np.asarray(Xa[ya <= 3].mean(0)).ravel(); lo /= np.linalg.norm(lo) + 1e-9
        sa = np.c_[Xa @ cen, Xa @ lo]; sb = np.c_[Xb @ cen, Xb @ lo]
        A = np.c_[F.iloc[a][base_cols].values, sa]; B = np.c_[F.iloc[b][base_cols].values, sb]
        s = StandardScaler().fit(A); mu = ya.mean()
        k = ConstantKernel(1.0) * RBF(np.ones(A.shape[1]) * 3) + WhiteKernel(0.5)
        m = GaussianProcessRegressor(k, random_state=0).fit(s.transform(A), ya - mu)
        return m.predict(s.transform(B)) + mu
    return fp


BASES["gpr_rich"] = gpr(COMPACT + RICH)
BASES["gpr_rich_small"] = gpr(COMPACT + RICH_SMALL)
BASES["gpr_topic"] = topic_sim(COMPACT)
BASES["gpr_rich_topic"] = topic_sim(COMPACT + RICH_SMALL)
BASES["ridge_rich"] = ridge(ALL_RICH)
BASES["lgbm_rich"] = lgbm(ALL_RICH)
BASES["ord_rich"] = ordinal(COMPACT + RICH, 1.0)
import lightgbm as _lgb
BASES["ridge_w"] = weighted(lambda: make_pipeline(StandardScaler(), Ridge(10.0)), ALL)
BASES["lgbm_w"] = weighted(lambda: _lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=5,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=4), BASE_COLS)
BASES["svr_w"] = weighted(lambda: make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.3)), COMPACT)
BASES["gpr_high"] = high_gate(COMPACT)
BASES["gpr_high_emb"] = high_gate(COMPACT, "embgemma", 0.05)
for _n in EMB:
    for _a in [100.0, 300.0, 1000.0, 3000.0]:
        BASES[f"emb_{_n}_r{int(_a)}"] = emb_ridge(_n, _a)
    BASES[f"emb_{_n}_only_r1000"] = emb_ridge(_n, 1000.0, wf=0.0)
    BASES[f"emb_{_n}_w5_r100"] = emb_ridge(_n, 100.0, wf=5.0, cols=COMPACT)
    BASES[f"emb_{_n}_svr"] = emb_ridge(_n, kind="svr", cols=COMPACT)


def inner_oof(names, a, ya, seed):
    Z = np.zeros((len(a), len(names)))
    for ia, ib in StratifiedKFold(5, shuffle=True, random_state=seed).split(a, ya):
        for j, n in enumerate(names):
            Z[ib, j] = BASES[n](a[ia], ya[ia], a[ib])
    return Z


def fit_stacker(Z, y):
    """Non-negative least squares with intercept (on centred preds); weights renormalised loosely."""
    mu = Z.mean(0); A = np.c_[Z - mu, np.ones(len(y))]
    w, _ = nnls(np.c_[Z - mu], y - y.mean())
    return lambda Zn: (Zn - mu) @ w + y.mean(), w


def run(names, n_rep=5, tag=None, single=False):
    t0 = time.time()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=SEED)
    qr, qt, maes, W = [], [], [], []
    oof = np.zeros((n_rep, len(y)))
    for k, (a, b) in enumerate(rskf.split(np.zeros(len(y)), y)):
        Z = inner_oof(names, a, y[a], SEED + k)
        f, w = fit_stacker(Z, y[a]) if len(names) > 1 else ((lambda Zn: Zn[:, 0]), np.ones(1))
        thr = fit_thr(f(Z), y[a])
        Zb = np.column_stack([BASES[n](a, y[a], b) for n in names])
        p = f(Zb); oof[k // 5, b] = p
        lab = apply_thr(p, thr)
        qr.append(qwk(y[b], to_labels(p))); qt.append(qwk(y[b], lab)); maes.append(mean_absolute_error(y[b], lab)); W.append(w)
    res = dict(method=tag or "+".join(names), qwk_round=np.mean(qr), qwk_thr=np.mean(qt), qwk_thr_sd=np.std(qt),
               mae_thr=np.mean(maes), pooled_round=np.mean([qwk(y, to_labels(o)) for o in oof]),
               weights=dict(zip(names, np.round(np.mean(W, 0), 3).tolist())), secs=round(time.time() - t0))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    with open(f"{RESULTS}/stack_results.jsonl", "a") as fh:
        fh.write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in res.items()}) + "\n")
    np.save(f"{RESULTS}/oof_stack_{res['method'][:60]}.npy", oof)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bases", default=""); ap.add_argument("--tag")
    ap.add_argument("--singles", action="store_true"); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if a.singles:
        for n in (a.bases.split(",") if a.bases else BASES):
            run([n], a.reps)
    else:
        run(a.bases.split(",") if a.bases else list(BASES), a.reps, a.tag)
