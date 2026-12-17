"""Richer Nepali linguistic features: agreement-error heuristics, MTLD, sentence variety,
syllable/tatsam sophistication, topic keyword density, essay structure flags."""
import re, numpy as np, pandas as pd
from features import tokens

SPLIT = re.compile(r"[।?!|]+")
CONS = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
IND_V = "अआइईउऊऋएऐओऔ"
TOPIC = ["अनुशासन", "अनुशासित", "नियम", "समय", "आज्ञा", "पालना", "आचरण", "व्यवहार", "कर्तव्य", "जिम्मेवार",
         "विद्यार्थी", "सफल", "सफलता", "जीवन", "समाज", "राष्ट्र", "शिक्षा", "गुरु", "अभिभावक", "मर्यादा", "संयम"]
CLOSE = ["अन्त्यमा", "निष्कर्ष", "अतः", "त्यसैले", "यसरी", "समग्रमा", "अन्तमा"]
FIRST_SG = re.compile(r"(छु|छुँ|थेँ|थें|एँ|एं|नेछु|दिनँ|ँदिनँ|छैन|थिएँ|ुँला|ौँला|ुंला)$")
FIRST_PL = re.compile(r"(छौं|छौँ|यौं|यौँ|थ्यौं|थ्यौँ|नेछौं|नेछौँ|ौंला|ौँला|छैनौं|छैनौँ)$")
THIRD = re.compile(r"(छ|छन्|छन|थियो|थिए|हो|हुन्|हुन|गर्छ|पर्छ|सक्छ|नेछ|छैन|ुन्छ)$")


def syllables(w):
    n = 0
    for i, ch in enumerate(w):
        if ch in IND_V: n += 1
        elif ch in CONS and not (i + 1 < len(w) and w[i + 1] == "्"): n += 1
    return max(n, 1)


def mtld(toks, thr=0.72):
    def one(seq):
        f, types, cnt = 0.0, set(), 0
        for w in seq:
            types.add(w); cnt += 1
            if len(types) / cnt <= thr: f += 1; types, cnt = set(), 0
        if cnt: f += (1 - len(types) / cnt) / (1 - thr)
        return len(seq) / f if f else len(seq)
    if len(toks) < 10: return float(len(toks))
    return (one(toks) + one(toks[::-1])) / 2


def agreement(sents):
    """Count pronoun-verb agreement mismatches: subject pronoun (first token) vs sentence-final verb."""
    checked = bad = 0
    for s in sents:
        t = tokens(s)
        if len(t) < 2: continue
        subj, v = t[0], t[-1]
        if subj == "म":
            checked += 1; bad += bool(FIRST_PL.search(v) or (THIRD.search(v) and not FIRST_SG.search(v) and v not in ("हो",)))
        elif subj == "हामी":
            checked += 1; bad += bool(FIRST_SG.search(v) or (THIRD.search(v) and not FIRST_PL.search(v) and v not in ("हो", "हौं", "हौँ")))
        elif subj in ("ऊ", "उनी", "उहाँ", "यो", "त्यो"):
            checked += 1; bad += bool(FIRST_SG.search(v) or FIRST_PL.search(v))
    return checked, bad


def featurize3(texts):
    rows = []
    for t in texts:
        toks = tokens(t); nw = max(len(toks), 1)
        sents = [s.strip() for s in SPLIT.split(t) if len(tokens(s)) > 0]
        sl = np.array([len(tokens(s)) for s in sents]) if sents else np.array([0])
        syl = np.array([syllables(w) for w in toks]) if toks else np.array([1])
        chk, bad = agreement(sents)
        paras = [p for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
        first = sents[0] if sents else ""; last = " ".join(sents[-2:]) if sents else ""
        rows.append(dict(
            sent_mean=sl.mean(), sent_sd=sl.std(), sent_cv=sl.std() / max(sl.mean(), 1),
            sent_max=sl.max(), short_sent=(sl <= 3).mean(), long_sent=(sl >= 20).mean(),
            mtld=mtld(toks), log_mtld=np.log1p(mtld(toks)),
            syl_mean=syl.mean(), polysyl=(syl >= 4).mean(),
            tatsam=(t.count("ष") + t.count("ृ") + t.count("ऋ") + t.count("ः") + t.count("क्ष") + t.count("ज्ञ")) / nw,
            agree_checked=chk, agree_err=bad, agree_err_rate=bad / max(chk, 1),
            topic_density=sum(1 for w in toks if any(w.startswith(k) for k in TOPIC)) / nw,
            topic_types=sum(1 for k in TOPIC if any(w.startswith(k) for w in toks)),
            anusasan_count=sum(1 for w in toks if w.startswith("अनुशासन")),
            n_paras=len(paras), log_paras=np.log1p(len(paras)),
            intro_def=int(("भनेको" in first) or first.endswith("हो") or ("भन्नाले" in first)),
            has_conclusion=int(any(c in last for c in CLOSE)),
            title_line=int(bool(paras) and len(tokens(paras[0])) <= 4),
        ))
    return pd.DataFrame(rows)
