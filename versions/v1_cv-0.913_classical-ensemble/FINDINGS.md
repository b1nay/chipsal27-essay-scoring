# NESA baseline: findings and method

*2026-12-09. Code is on branch `claude/project-thread-kq3iht` of b1nay/chipsal27-essay-scoring (committed locally, not pushed). A copy is in `baseline/baseline_code.tar.gz`.*

## Headline

A supervised ensemble of cheap handcrafted features reaches **QWK 0.913 ± 0.016** in repeated stratified cross-validation on the 341 training essays. **Essay length alone reaches 0.890.** Everything else adds only about 0.02, which is close to the fold-to-fold noise (±0.015).

## 1. Data findings

| Score | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Essays | 29 | 41 | 54 | 62 | 66 | 50 | 20 | 10 | 6 | 3 |
| Median words | 38 | 62 | 90 | 112 | 146 | 227 | 299 | 278 | 383 | 352 |

- The labels are skewed. 82% of essays score 2 to 6, and only 19 essays score 8 or higher.
- Median length rises almost monotonically with score.
- The Spearman correlation between score and log character count is **0.93**. It is 0.93 for word count, 0.91 for distinct words and 0.86 for sentence count.
- The type-token ratio correlates negatively (-0.67). This happens only because longer texts repeat words more; it is not a sign that vocabulary is worse.
- Eval essays have the same length profile as train (median 123 words vs 125), so length should transfer to eval.

**Signal beyond length.** These are partial correlations with the residual after regressing score on log word count:
- Share of Devanagari characters: +0.29. Fewer Latin or stray characters goes with higher scores.
- Average word length: +0.23. Longer words go with higher scores.
- Share of words that are rare in the whole corpus: -0.18. This is the misspelling proxy, since correct spellings recur across writers and misspellings tend to be one-offs.
- Share of words that are common in the corpus: +0.16. This is the same spelling signal from the other side.
- Punctuation habits (। usage and spacing): about ±0.15.

These effects are real but small next to length.

## 2. Evaluation setup

- **Cross-validation:** stratified 5-fold, repeated 5 times with seed 42, giving 25 fits per method. I report the mean and standard deviation of the per-fold QWK.
- **QWK:** computed over the fixed labels 1 to 10, which is the competition metric. I use a fast numpy version that matches sklearn `cohen_kappa_score(labels=1..10, weights='quadratic')` exactly.
- **Two ways to turn continuous scores into labels:**
  - **Rounded:** round to the nearest integer and clip to 1 to 10.
  - **Nested thresholds:** 9 cut points are fitted by coordinate descent to maximise QWK. They are fitted on inner 5-fold out-of-fold predictions of the training part of each fold only, then applied to that fold's held-out essays. There is no leakage, so these numbers are honest.

## 3. Results

| Method | QWK, rounded | QWK, nested thresholds | MAE, rounded |
|---|---|---|---|
| Length only (ridge on log word count) | 0.890 ± 0.014 | 0.898 ± 0.016 | 0.54 |
| Length, distinct words and sentence count | 0.890 ± 0.015 | 0.904 ± 0.017 | 0.55 |
| Handcrafted features, ridge | 0.901 ± 0.015 | 0.907 ± 0.014 | 0.54 |
| Handcrafted features, SVR (RBF kernel) | 0.888 ± 0.018 | 0.887 ± 0.023 | 0.59 |
| Handcrafted features, LightGBM regression | 0.910 ± 0.015 | 0.904 ± 0.019 | 0.53 |
| Handcrafted features, LightGBM classifier (expected score) | 0.883 ± 0.016 | 0.896 ± 0.025 | 0.55 |
| Character TF-IDF (1 to 5-grams), ridge | 0.771 ± 0.031 | 0.845 ± 0.027 | 0.84 |
| Word TF-IDF (1 to 2-grams), ridge | 0.648 ± 0.039 | 0.795 ± 0.030 | 1.02 |
| Character TF-IDF + features, ridge | 0.905 ± 0.016 | 0.906 ± 0.015 | 0.52 |
| Feature ridge + character TF-IDF fitted on its residuals | 0.901 ± 0.015 | 0.909 ± 0.014 | 0.54 |
| Ensemble of feature ridge and LightGBM | 0.912 ± 0.013 | 0.910 ± 0.016 | 0.52 |
| **Ensemble: feature ridge, SVR, LightGBM and character TF-IDF + features (submitted)** | 0.910 ± 0.013 | **0.913 ± 0.016** | 0.52 |

## 4. What produced 0.91

1. **Handcrafted features (34 in total):**
   - Length: words, characters, distinct words and sentences, in raw and log form.
   - Lexical variety: type-token ratio and root type-token ratio.
   - Sentence structure: words per sentence and paragraph count.
   - Word length: mean, standard deviation and share of long words.
   - Script mix: Devanagari share and Latin share.
   - Orthography: conjunct (halant) rate, chandrabindu and anusvara rate, visarga rate, and zero-width joiner and non-joiner use.
   - Spelling-choice ratios: ि vs ी, ु vs ू, स/श/ष and ब/व.
   - Punctuation: । rate, space before ।, commas, question and exclamation marks, and quotation marks.
   - Corpus-frequency spelling proxies: the share of words that appear in at least 5 or at least 20 documents, the share of words that appear only once, and the mean log document frequency. Document frequencies are counted on unlabeled train and eval text.
2. **Several model families averaged:** ridge, RBF SVR, a shallow LightGBM, and ridge on character TF-IDF combined with the scaled features. Averaging them lowers the variance.
3. **QWK-tuned cut points** fitted on out-of-fold predictions. They mainly push predictions toward the extremes. Plain regression shrinks toward the mean, and QWK penalises that.
4. **The final model** is fitted on all 341 training essays. Its cut points come from 3 seeds of 5-fold out-of-fold predictions on train.

In LightGBM, about 76% of the gain comes from log character count alone.

## 5. Notes for paper 1 (improving on NESA)

- A supervised length and features baseline already reaches about 0.91 QWK in CV. Any LLM pipeline has to beat this number, and the original paper does not report one.
- **Errors are concentrated at the top of the scale.** The ensemble's mean signed error is -1.1 at score 8, -1.3 at score 9 and -2.3 at score 10, against about ±0.4 for scores 1 to 6. With only 19 essays scoring 8 or higher, the model under-predicts strong essays. Ways to improve:
  - Ordinal or cost-sensitive losses.
  - Oversampling the high scores.
  - Content-quality signals that do not depend on length, such as LLM rubric scores used as features.
- There is room for transformers and LLMs to add signal beyond length on spelling, grammar and coherence. That signal is real (partial correlation about 0.2 to 0.3) but small.
- External data: NepAES (ASAP machine-translated into Nepali) could be used for pretraining or for auxiliary features.

## 6. Notes for paper 2 (critiquing NESA)

- **Length explains most of the variance in the scores.** Word count alone reaches QWK 0.89, and log characters correlate at 0.93. A benchmark whose labels follow length this closely mostly measures how much a student wrote. LLM gains reported against zero-shot baselines, with no length or feature baseline alongside them, are hard to interpret.
- **Content n-grams alone do much worse than word count** (character TF-IDF 0.77, word TF-IDF 0.65). The topical content says little about the score beyond length.
- **The top of the scale is too thin.** Only 19 essays score 8 to 10 and 3 score 10. QWK on 72 test essays is noisy: folds of about 68 essays vary by ±0.015 even for a fixed method. A rank difference of 0.01 to 0.02 on the leaderboard is within noise.
- **Suggested checks:** test whether the zero-shot and multi-agent scores correlate with length more than the human scores do (length bias); test them on length-controlled subsets; report bootstrap confidence intervals.

## 7. Open items

- **Transformers are untested.** This cloud session cannot reach Hugging Face. A personal environment called "chipsal27-essay-scoring" that allows it now exists; start a new session on it to run `src/run_transformer.py embed <model>`. Candidate models are XLM-R, MuRIL, NepBERTa, NepaliBERT, LaBSE and multilingual-e5.
- **No GPU** (4 CPUs, 15 GB RAM), so fine-tuning should be done elsewhere.
- **No real eval score yet.** All numbers here are cross-validation estimates; the Codabench eval score is still to come.
- The branch has not been pushed and no pull request has been opened, pending your OK.

## Internal note

There is a separate decoy dev-phase file, `baseline/decoy/submission_decoy.zip`, with expected QWK of about 0.3. It mixes 25 real predictions with 47 random ones, to keep our real dev score off the public leaderboard. The dev phase is not ranked.

## Reproduce

```
pip install -r requirements.txt
cd src
python run_classical.py
python predict.py ens_classical eval
```

Data goes in `~/data`, or set `NESA_DATA`. Per-method results are appended to `results/cv_results.jsonl`.
