# NESA stacked pipeline: results (2026-12-13)

All numbers are QWK over labels 1 to 10, from **fully nested** repeated stratified 5-fold CV on the 341 training essays. Cut points are fitted only on the training part of each fold. The ± is the SD across folds.

## Headline
- The best single model is a **Gaussian-process regressor on 19 compact features: 0.913 ± 0.014** (5x5 CV). The old classical ensemble scored 0.910 to 0.913.
- The Colab stack (GPR + fine-tuned XLM-R large + char TF-IDF) scored **0.914 ± 0.013** in CV and **0.9129** on the Codabench eval set. The GPR-only submission scored 0.8927 on eval, which is within noise for 72 essays.
- **Every pipeline lands at 0.91 to 0.92.** Neither transformers, embeddings, stacking nor class rebalancing moves that ceiling by more than noise. 0.98 is not reachable on this data.

## Components
| Component | CV QWK | Notes |
|---|---|---|
| Length only (ridge) | 0.898 | old baseline |
| GPR, compact features incl. hunspell spell-check | **0.913 ± 0.014** | best single model |
| LightGBM, features | 0.901 to 0.905 (thr), 0.914 (rounded) | |
| Ordinal logistic (cumulative), features | 0.903 | |
| ExtraTrees, features | 0.908 | |
| Char TF-IDF + features, ridge | 0.907 | |
| Embeddings + features, ridge (XLM-R / LaBSE / EmbeddingGemma / Qwen3-Emb, CPU) | 0.86 to 0.89 | below features alone |
| Colab: bge-m3 / e5-large / LaBSE + ridge | 0.85 to 0.87 (OOF) | |
| Colab: fine-tuned XLM-R large | 0.888 (OOF) | adds about 0.001 to the stack |
| Colab: fine-tuned MuRIL / IndicBERT v2 | 0.83 / 0.77 (OOF) | |
| Class-weighted ridge / LightGBM | 0.898 / 0.900 | |
| GPR + learned P(score at least 8) correction | 0.905 to 0.908 | |
| Stack: 6 feature models | 0.911 ± 0.020 | |
| Stack: features + embeddings | 0.909 ± 0.019 | |
| Stack: GPR + LightGBM + ordinal | 0.908 ± 0.011 | |

## Why it plateaus
- The Spearman correlation between log length and score is 0.93. Most of the signal is length, and every model already captures it.
- The remaining error sits at the top of the scale. OOF bias is -1.2 at score 8, -1.2 at 9 and -2.3 at 10, against ±0.3 for scores 1 to 7. Essays scoring 7 to 10 have similar lengths (medians of 280 to 380 words), and only 19 training essays score 8 or higher. No feature, embedding or fine-tuned encoder separated them, and neither did class weights or a dedicated high-score classifier.
- On a 72-essay eval or test set, the score moves by about ±0.015 to 0.02 between samples. So 0.893, 0.913 and 0.93 cannot be reliably told apart.

## What is still worth trying
1. **An LLM rubric score as a feature** (the notebook's optional cell 5, which needs an API key). It is the only signal left that judges content quality independently of length, so it is the most likely fix for the 8 to 10 essays.
2. **Submit a blend, not a single model.** It has lower variance on 72 essays. Do not pick models by eval-leaderboard score.
3. For the critique paper, report the length-only baseline (0.898) next to every model. Report CIs from a bootstrap over the 72 test essays.

## Files
- `nesa_stacked_pipeline.ipynb`: the Colab GPU pipeline.
- `eval_gpr/`: the GPR-only eval submission (Codabench 0.8927).
- Code: `src/features2.py`, `src/stack.py`, `src/predict_stack.py`, `src/embed.py`, `src/finetune.py`, committed locally on branch `claude/project-thread-i9xkp5` (not pushed).

## Update 2026-12-14: augmentation and richer Nepali features (nested CV)
| Variant | CV QWK (thresholds) | Baseline it modifies |
|---|---|---|
| GPR, compact features (reference) | 0.912 to 0.913 | |
| + pseudo-labelled eval essays (teacher = GPR + LGBM + TF-IDF, inside folds) | 0.913 | GPR |
| + SMOTE-style interpolated essays, scores 7 and up | 0.886 | GPR |
| + duplicated high-score essays with jitter | 0.905 | GPR |
| LightGBM + pseudo / SMOTE / duplication | 0.904 / 0.904 / 0.905 | LightGBM 0.901 to 0.905 |
| GPR + 10 richer features (syllables, tatsam, topic, conclusion, MTLD, agreement, sentence CV) | 0.905 | GPR |
| GPR + 3 best richer features | 0.905 | GPR |
| GPR + fold-internal similarity to high- and low-score essay centroids | 0.904 | GPR |
| LightGBM, all features + richer | 0.909 | LightGBM 0.901 |
| Ridge / ordinal, + richer | 0.892 / 0.895 | 0.905 / 0.903 |

Richer features do carry signal beyond length: the partial correlation after controlling for length is +0.21 for syllables per word, +0.18 for topic-word coverage and +0.13 for having a conclusion marker. But they don't improve CV, because GPR already captures most of it through spell-check and lexicon features. The agreement-error heuristic shows no signal (partial correlation +0.03). Augmentation doesn't help either: synthetic essays get labels the raters never gave, and the pseudo-labels add only what the teacher already knows.

Multi-head XLM-R large notebook (Huber + CORN + soft-QWK + trait heads, feature fusion, stretch + Powell thresholds): `nesa_multihead_xlmr.ipynb`.
