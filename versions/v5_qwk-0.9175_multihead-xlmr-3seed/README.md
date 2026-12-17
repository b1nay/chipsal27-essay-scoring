# v5: multi-head XLM-R large, 3 seeds (Codabench eval QWK 0.9175, current best)

**Score:** 0.9175 on the Codabench eval set (leaderboard leader at the time: 0.92). Best submission so far.

**Changes from v4** (same notebook otherwise):

| Setting | v4 | v5 |
|---|---|---|
| `N_SEEDS` (predictions averaged) | 1 | 3 |
| `EPOCHS` | 6 | 8 |
| Loss weights reg / corn / qwk | 0.4 / 0.3 / 0.3 | 0.2 / 0.5 / 0.3 |
| Huber delta | 0.1 | 1.0 |

**Run:** open [nesa_multihead_xlmr_3seed.ipynb](nesa_multihead_xlmr_3seed.ipynb) in Colab with a GPU, upload the data, Run all. For the test phase, add `test.csv` and rerun.
