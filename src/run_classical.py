"""Classical baselines evaluated with repeated stratified CV. Usage: python run_classical.py [method ...]"""
import sys, numpy as np, pandas as pd, warnings
from scipy.sparse import hstack, csr_matrix
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from common import load, evaluate
from features import Lexicon, featurize
warnings.filterwarnings("ignore")

tr, ev, te = load()
alltexts = pd.concat([tr.text, ev.text] + ([te.text] if te is not None else []))
LEX = Lexicon(alltexts)
y = tr.label.values
F = featurize(tr.text, LEX)
FCOLS = list(F.columns)
idx = np.arange(len(tr))  # models receive row indices; look up text/features


def ridge_cols(cols, alpha=1.0):
    def fp(itr, ytr, ite):
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        m.fit(F.iloc[itr][cols], ytr)
        return m.predict(F.iloc[ite][cols])
    return fp


def svr_feats(C=3.0):
    def fp(itr, ytr, ite):
        m = make_pipeline(StandardScaler(), SVR(C=C, epsilon=0.3))
        m.fit(F.iloc[itr][FCOLS], ytr)
        return m.predict(F.iloc[ite][FCOLS])
    return fp


def lgbm_feats():
    import lightgbm as lgb
    def fp(itr, ytr, ite):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                              verbose=-1, random_state=0)
        m.fit(F.iloc[itr][FCOLS], ytr)
        return m.predict(F.iloc[ite][FCOLS])
    return fp


def tfidf(analyzer="char_wb", ngram=(1, 5), alpha=3.0, with_feats=False, model="ridge"):
    def fp(itr, ytr, ite):
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, sublinear_tf=True, min_df=2,
                            max_features=200000)
        Xtr = v.fit_transform(tr.text.iloc[itr]); Xte = v.transform(tr.text.iloc[ite])
        if with_feats:
            s = StandardScaler().fit(F.iloc[itr][FCOLS])
            w = 0.3
            Xtr = hstack([Xtr, csr_matrix(w * s.transform(F.iloc[itr][FCOLS]))]).tocsr()
            Xte = hstack([Xte, csr_matrix(w * s.transform(F.iloc[ite][FCOLS]))]).tocsr()
        m = Ridge(alpha=alpha) if model == "ridge" else SVR(kernel="linear", C=1.0, epsilon=0.3)
        mu = ytr.mean()
        m.fit(Xtr, ytr - mu)
        return m.predict(Xte) + mu
    return fp


def mean_of(*fps, weights=None):
    def fp(itr, ytr, ite):
        P = np.array([f(itr, ytr, ite) for f in fps])
        w = np.ones(len(fps)) / len(fps) if weights is None else np.array(weights) / np.sum(weights)
        return w @ P
    return fp


METHODS = {
    "length_only": ridge_cols(["log_words"]),
    "length3": ridge_cols(["log_words", "log_types", "log_sent"]),
    "feats_ridge": ridge_cols(FCOLS, alpha=10.0),
    "feats_svr": svr_feats(),
    "feats_lgbm": lgbm_feats(),
    "tfidf_char_ridge": tfidf("char_wb", (1, 5), alpha=1.0),
    "tfidf_word_ridge": tfidf("word", (1, 2), alpha=1.0),
    "tfidf_char_feats_ridge": tfidf("char_wb", (1, 5), alpha=1.0, with_feats=True),
}
def residual(base, analyzer="char_wb", ngram=(1, 5), alpha=10.0):
    """Base feature model + char TF-IDF ridge fitted on the base model's inner-OOF residuals."""
    from sklearn.model_selection import KFold
    def fp(itr, ytr, ite):
        itr = np.asarray(itr); inner = np.zeros(len(itr))
        for a, b in KFold(5, shuffle=True, random_state=1).split(itr):
            inner[b] = base(itr[a], ytr[a], itr[b])
        v = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, sublinear_tf=True, min_df=2)
        Xtr = v.fit_transform(tr.text.iloc[itr]); Xte = v.transform(tr.text.iloc[ite])
        m = Ridge(alpha=alpha).fit(Xtr, ytr - inner)
        return base(itr, ytr, ite) + m.predict(Xte)
    return fp


def lgbm_cls():
    """LightGBM multiclass -> expected score."""
    import lightgbm as lgb
    def fp(itr, ytr, ite):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=5, min_child_samples=8,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0,
                               verbose=-1, random_state=0)
        m.fit(F.iloc[itr][FCOLS], ytr)
        return m.predict_proba(F.iloc[ite][FCOLS]) @ m.classes_
    return fp


METHODS["feats_ridge_resid_char"] = residual(METHODS["feats_ridge"])
METHODS["feats_lgbm_cls"] = lgbm_cls()
METHODS["ens_ridge_lgbm"] = mean_of(METHODS["feats_ridge"], METHODS["feats_lgbm"])
METHODS["ens_classical"] = mean_of(METHODS["feats_ridge"], METHODS["feats_svr"], METHODS["feats_lgbm"],
                                   METHODS["tfidf_char_feats_ridge"])

if __name__ == "__main__":
    names = sys.argv[1:] or list(METHODS)
    for n in names:
        evaluate(n, METHODS[n], idx, y)
