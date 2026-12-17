"""Extra features beyond length: hunspell spelling-error rates (LibreOffice ne_NP dictionary),
character n-gram LM fluency, repetition and compression, discourse markers."""
import os, re, zlib, numpy as np, pandas as pd
from collections import Counter
from features import tokens

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resources")
_DICT = None; _CACHE = {}


def spell_ok(w):
    global _DICT
    if _DICT is None:
        from spylls.hunspell import Dictionary
        _DICT = Dictionary.from_files(os.path.join(RES, "ne_NP"))
    if w not in _CACHE:
        try: _CACHE[w] = bool(_DICT.lookup(w))
        except Exception: _CACHE[w] = False
    return _CACHE[w]


DEVW = re.compile(r"^[ऀ-ॿ‌‍]+$")
CONNECTIVES = ["तर", "त्यसैले", "किनभने", "किनकि", "यसैले", "अर्थात्", "उदाहरण", "पनि", "तथा", "र",
               "यसरी", "अन्त्यमा", "निष्कर्ष", "जस्तै", "भने", "त्यसकारण", "साथै", "यद्यपि", "अतः"]


class CharLM:
    """Add-k smoothed char 4-gram LM fitted on a reference set of texts (caller passes
    training-fold texts only to avoid leakage when used as a feature)."""
    def __init__(self, texts, n=4, k=0.1):
        self.n, self.k = n, k
        self.c, self.h = Counter(), Counter()
        V = set()
        for t in texts:
            s = " " * (n - 1) + t
            V.update(s)
            for i in range(n - 1, len(s)):
                self.c[s[i - n + 1:i + 1]] += 1; self.h[s[i - n + 1:i]] += 1
        self.V = len(V) + 1

    def nll(self, t):
        n = self.n; s = " " * (n - 1) + t
        lp = [np.log((self.c[s[i - n + 1:i + 1]] + self.k) / (self.h[s[i - n + 1:i]] + self.k * self.V))
              for i in range(n - 1, len(s))]
        return -np.mean(lp) if lp else 0.0


def featurize2(texts):
    rows = []
    for t in texts:
        toks = tokens(t)
        dev = [w for w in toks if DEVW.match(w)]
        ok = np.array([spell_ok(w) for w in dev]) if dev else np.array([True])
        types = list(set(dev))
        okt = np.array([spell_ok(w) for w in types]) if types else np.array([True])
        nw = max(len(toks), 1)
        sents = [s.strip() for s in re.split(r"[।?!|]+", t) if s.strip()]
        sc = Counter(sents)
        b = t.encode("utf8")
        tri = Counter(zip(toks, toks[1:], toks[2:]))
        cnt = Counter(toks)
        r = dict(
            spell_err=1 - ok.mean(), spell_err_types=1 - okt.mean(),
            n_spell_err=float((~ok).sum()), log_n_correct=np.log1p(ok.sum()),
            log_n_correct_types=np.log1p(okt.sum()),
            dup_sent=sum(v - 1 for v in sc.values()) / max(len(sents), 1),
            rep_trigram=sum(v - 1 for v in tri.values()) / nw,
            top_word_share=(cnt.most_common(1)[0][1] / nw) if cnt else 0,
            compress=len(zlib.compress(b)) / max(len(b), 1),
            log_compressed=np.log1p(len(zlib.compress(b))),
            connectives=sum(cnt[c] for c in CONNECTIVES) / nw,
            n_connective_types=sum(1 for c in CONNECTIVES if cnt[c] > 0),
            sent_len_sd=np.std([len(s.split()) for s in sents]) if sents else 0,
            hapax_rate=sum(1 for v in cnt.values() if v == 1) / nw,
        )
        rows.append(r)
    return pd.DataFrame(rows)
