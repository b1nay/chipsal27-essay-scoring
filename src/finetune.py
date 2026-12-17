"""CPU fine-tuning of a local encoder checkpoint with regression head (same code as the Colab notebook).
Writes oof_ft_<name>.npy / eval_ft_<name>.npy into $NESA_WORK using the shared 5 folds (seed 42).
Usage: python finetune.py name /path/to/checkpoint [epochs] [maxlen]"""
import os, sys, gc, time, numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedKFold
from common import load, qwk, to_labels
torch.set_num_threads(4)
DEVICE = "cpu"; SEED = 42; NFOLD = 5
WORK = os.environ.get("NESA_WORK", "/tmp/nesa_work"); os.makedirs(WORK, exist_ok=True)
tr, ev, te = load(); y = tr.label.values.astype(int)
FOLDS = list(StratifiedKFold(NFOLD, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
def save_component(name, oof, pev, pte=None):
    np.save(f"{WORK}/oof_{name}.npy", oof); np.save(f"{WORK}/eval_{name}.npy", pev)
    if pte is not None: np.save(f"{WORK}/test_{name}.npy", pte)
    print(f"{name:28s} OOF QWK rounded {qwk(y, to_labels(oof)):.4f}", flush=True)
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
MAXLEN, HEAD = 512, 384
FIXED_EPOCHS = None   # e.g. 6 for strictly honest OOF; None -> best epoch per fold

def encode(tok, texts):
    ids = []
    for t in texts:
        x = tok(t, add_special_tokens=False)["input_ids"]; room = MAXLEN - 2
        if len(x) > room: x = x[:HEAD] + x[-(room - HEAD):]
        ids.append([tok.cls_token_id] + x + [tok.sep_token_id])
    return ids
def batches(ids, ys, bs, shuffle, pad):
    order = np.random.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for i in range(0, len(ids), bs):
        idx = order[i:i+bs]; L = max(len(ids[j]) for j in idx)
        x = torch.full((len(idx), L), pad); m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx): x[r, :len(ids[j])] = torch.tensor(ids[j]); m[r, :len(ids[j])] = 1
        yield x.to(DEVICE), m.to(DEVICE), (torch.tensor(ys[idx], dtype=torch.float32).to(DEVICE) if ys is not None else None)

class Reg(torch.nn.Module):
    def __init__(s, mid):
        super().__init__(); s.enc = AutoModel.from_pretrained(mid); h = s.enc.config.hidden_size
        s.drop = torch.nn.Dropout(0.1); s.head = torch.nn.Linear(h, 1)
    def forward(s, x, m):
        hs = s.enc(input_ids=x, attention_mask=m).last_hidden_state
        pooled = (hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)   # mean pooling
        return s.head(s.drop(pooled)).squeeze(-1)

def predict(model, ids, pad, bs=16):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        for x, m, _ in batches(ids, None, bs, False, pad): out.append(model(x, m).float().cpu().numpy())
    return np.concatenate(out) * 9 + 1

def finetune(name, mid, epochs=8, lr=3e-5, bs=8, grad_acc=2, decay=0.9, seed=SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(mid); pad = tok.pad_token_id
    I_tr, I_ev = encode(tok, tr.text), encode(tok, ev.text); I_te = encode(tok, te.text) if te is not None else None
    yn = (y - 1) / 9.0; oof = np.zeros(len(y)); pev = np.zeros(len(ev)); pte = np.zeros(len(te)) if te is not None else None
    if "large" in mid: lr, bs, grad_acc = 1e-5, 4, 4
    for f, (a, b) in enumerate(FOLDS):
        model = Reg(mid).to(DEVICE)
        layers = [model.enc.embeddings] + list(model.enc.encoder.layer); n = len(layers); groups = []
        for i, L in enumerate(layers): groups.append({"params": L.parameters(), "lr": lr * decay ** (n - 1 - i)})
        groups.append({"params": list(model.head.parameters()), "lr": lr * 20})
        rest = [p for nm, p in model.enc.named_parameters() if not (nm.startswith("embeddings") or nm.startswith("encoder.layer"))]
        if rest: groups.append({"params": rest, "lr": lr})
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        steps = epochs * int(np.ceil(len(a) / bs / grad_acc)); sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")
        A = [I_tr[i] for i in a]; B = [I_tr[i] for i in b]; best = (-1, None, None, None)
        for ep in range(epochs):
            model.train(); k = 0
            for x, m, t in batches(A, yn[a], bs, True, pad):
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    loss = torch.nn.functional.mse_loss(model(x, m).float(), t) / grad_acc
                scaler.scale(loss).backward(); k += 1
                if k % grad_acc == 0:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
            pb = predict(model, B, pad); s = qwk(y[b], to_labels(pb))
            print(f"{name} fold {f} ep {ep} QWK {s:.4f} t={time.time():.0f}", flush=True)
            take = (ep == FIXED_EPOCHS - 1) if FIXED_EPOCHS else s > best[0]
            if take:
                best = (s, pb, predict(model, I_ev, pad), predict(model, I_te, pad) if I_te is not None else None)
        oof[b] = best[1]; pev += best[2] / NFOLD
        if I_te is not None: pte += best[3] / NFOLD
        del model, opt; gc.collect(); torch.cuda.empty_cache()
    save_component(f"ft_{name}", oof, pev, pte)


if __name__ == "__main__":
    name, mid = sys.argv[1], sys.argv[2]
    ep = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    if len(sys.argv) > 4: MAXLEN = int(sys.argv[4]); HEAD = int(MAXLEN * 0.75)
    t0 = time.time(); finetune(name, mid, epochs=ep, bs=8, grad_acc=2); print("done", round((time.time()-t0)/60, 1), "min")
