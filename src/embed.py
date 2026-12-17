"""Compute document embeddings for train+eval(+test) and cache to results/emb_<name>.npy.
Long essays are chunked and chunk embeddings mean-pooled. Usage: python embed.py name [name...]
  labse, xlmr  : HF transformers checkpoints in $NESA_MODELS/<name>
  qwen3emb, embgemma : GGUF files in $NESA_GGUF/<name>.gguf via llama-cpp-python"""
import os, sys, time, numpy as np, pandas as pd
from common import load, RESULTS
MODELS = os.environ.get("NESA_MODELS", "/tmp/models"); GGUF = os.environ.get("NESA_GGUF", "/tmp/gguf")
tr, ev, te = load()
texts = pd.concat([tr.text, ev.text] + ([te.text] if te is not None else [])).tolist()


def hf_embed(path, pool):
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(path); m = AutoModel.from_pretrained(path).eval()
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        chunks = [ids[i:i + 510] for i in range(0, max(len(ids), 1), 510)] or [[]]
        E = []
        with torch.no_grad():
            for c in chunks:
                x = torch.tensor([[tok.cls_token_id] + c + [tok.sep_token_id]])
                o = m(input_ids=x)
                e = o.pooler_output[0] if pool == "pooler" else o.last_hidden_state[0].mean(0)
                E.append(torch.nn.functional.normalize(e, dim=0).numpy())
        out.append(np.mean(E, 0))
    return np.array(out)


def gguf_embed(path, prefix=""):
    from llama_cpp import Llama
    m = Llama(model_path=path, embedding=True, n_ctx=2048, n_threads=4, verbose=False)
    out = []
    for t in texts:
        toks = m.tokenize((prefix + t).encode("utf8"), add_bos=False)
        chunks = [toks[i:i + 1500] for i in range(0, len(toks), 1500)] or [toks]
        E = []
        for c in chunks:
            e = np.array(m.embed(m.detokenize(c).decode("utf8", "ignore")))
            if e.ndim > 1: e = e.mean(0)
            E.append(e / (np.linalg.norm(e) + 1e-9))
        out.append(np.mean(E, 0))
    return np.array(out)


SPECS = {
    "labse": lambda: hf_embed(f"{MODELS}/labse", "pooler"),
    "labse_mean": lambda: hf_embed(f"{MODELS}/labse", "mean"),
    "xlmr": lambda: hf_embed(f"{MODELS}/xlmr", "mean"),
    "qwen3emb": lambda: gguf_embed(f"{GGUF}/qwen3emb06.gguf"),
    "embgemma": lambda: gguf_embed(f"{GGUF}/embgemma.gguf", "task: sentence similarity | query: "),
}
if __name__ == "__main__":
    for n in sys.argv[1:]:
        t0 = time.time(); E = SPECS[n](); np.save(f"{RESULTS}/emb_{n}.npy", E)
        print(n, E.shape, round(time.time() - t0), "s", flush=True)
