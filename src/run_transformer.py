"""Transformer baselines (needs Hugging Face access; not runnable in the original session).
Mode 'embed': frozen mean-pooled embeddings + Ridge (stacked with handcrafted features).
Mode 'finetune': regression head fine-tuned per fold (slow on CPU; use a GPU).
Usage: python run_transformer.py embed xlm-roberta-base
Candidate models: xlm-roberta-base, xlm-roberta-large, google/muril-base-cased,
  Rajan/NepaliBERT, NepBERTa/NepBERTa, sentence-transformers/LaBSE, intfloat/multilingual-e5-large"""
import sys, os, numpy as np, torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from transformers import AutoTokenizer, AutoModel
import run_classical as rc
from common import evaluate, RESULTS

mode, name = sys.argv[1], sys.argv[2]
tag = name.replace("/", "_")
cache = os.path.join(RESULTS, f"emb_{tag}.npy")


def embed(texts, bs=8, max_len=512):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = m(**enc).last_hidden_state; mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * mask).sum(1) / mask.sum(1)).numpy())
    return np.vstack(out)


if mode == "embed":
    if not os.path.exists(cache):
        np.save(cache, embed(rc.tr.text.tolist()))
    E = np.load(cache)

    def emb_ridge(itr, ytr, ite):
        m = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(E[itr], ytr)
        return m.predict(E[ite])

    def emb_feats(itr, ytr, ite):
        X = np.hstack([E, rc.F[rc.FCOLS].values])
        m = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X[itr], ytr)
        return m.predict(X[ite])

    evaluate(f"emb_{tag}_ridge", emb_ridge, rc.idx, rc.y)
    evaluate(f"emb_{tag}_feats_ridge", emb_feats, rc.idx, rc.y)
    evaluate(f"ens_classical+emb_{tag}", rc.mean_of(rc.METHODS["ens_classical"], emb_feats), rc.idx, rc.y)
else:
    raise SystemExit("finetune mode: TODO once a GPU environment is available")
