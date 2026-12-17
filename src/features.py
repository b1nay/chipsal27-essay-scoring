"""Handcrafted features for Nepali essays (length, orthography, spelling-quality proxies)."""
import re, numpy as np, pandas as pd
from collections import Counter

DEV = re.compile(r"[ऀ-ॿ]")
TOK = re.compile(r"[ऀ-ॿ‌‍]+|[A-Za-z]+|\d+")
SENT = re.compile(r"[।?!|]+|\.(?=\s)")
HALANT = "्"


def tokens(t):
    return TOK.findall(t)


class Lexicon:
    """Corpus word frequencies from unlabeled text (train+eval+test). Correct spellings
    recur across writers; misspellings are idiosyncratic and rare."""
    def __init__(self, texts):
        self.df = Counter()
        for t in texts:
            self.df.update(set(tokens(t)))

    def feats(self, toks):
        if not toks:
            return [0, 0, 0, 0]
        d = np.array([self.df[w] for w in toks])
        return [np.mean(d >= 5), np.mean(d >= 20), np.mean(d <= 1), np.mean(np.log1p(d))]


def featurize(texts, lex):
    rows = []
    for t in texts:
        toks = tokens(t)
        nw = len(toks); nc = len(t)
        sents = [s for s in SENT.split(t) if s.strip()]
        dev = len(DEV.findall(t))
        types = len(set(toks))
        wl = [len(w) for w in toks] or [0]
        r = dict(
            log_words=np.log1p(nw), words=nw, log_chars=np.log1p(nc), types=types,
            log_types=np.log1p(types),
            ttr=types / max(nw, 1), root_ttr=types / np.sqrt(max(nw, 1)),
            n_sent=len(sents), log_sent=np.log1p(len(sents)),
            words_per_sent=nw / max(len(sents), 1),
            avg_wlen=np.mean(wl), sd_wlen=np.std(wl), long_words=np.mean(np.array(wl) >= 8),
            dev_ratio=dev / max(nc, 1),
            latin=len(re.findall(r"[A-Za-z]", t)) / max(nc, 1),
            halant_rate=t.count(HALANT) / max(dev, 1),
            chandra=(t.count("ँ") + t.count("ं")) / max(dev, 1),
            visarga=t.count("ः") / max(dev, 1),
            zwj=(t.count("‌") + t.count("‍")) / max(nw, 1),
            purna=(t.count("।") + t.count("|")) / max(nw, 1),
            comma=t.count(",") / max(nw, 1),
            q=(t.count("?") + t.count("!")) / max(nw, 1),
            quotes=sum(t.count(c) for c in "\"“”‘’'") / max(nw, 1),
            paras=t.count("\n") + 1,
            space_before_purna=len(re.findall(r"\s।", t)) / max(t.count("।"), 1),
            long_vowel_ii=t.count("ी") / max(t.count("ि") + t.count("ी"), 1),
            long_u=t.count("ू") / max(t.count("ु") + t.count("ू"), 1),
            sha=t.count("श") / max(t.count("स") + t.count("श") + t.count("ष"), 1),
            ba_va=t.count("व") / max(t.count("ब") + t.count("व"), 1),
        )
        lf = lex.feats(toks)
        r.update(lex5=lf[0], lex20=lf[1], hapax=lf[2], lexlog=lf[3])
        rows.append(r)
    return pd.DataFrame(rows)
