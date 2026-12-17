# v3: blend4 (Codabench eval QWK 0.9153)

**Score:** 0.9153 on the Codabench eval set (2nd on the leaderboard at the time).

**Model:** NNLS blend of four CPU models: `gpr_compact` (GPR on compact features), `lgbm_base` (LightGBM on features), `tfidf_all` (char TF-IDF + features ridge) and `ord_compact` (ordinal logistic). Stacker weights and cut points come from 3 seeds of 5-fold OOF predictions on train.

**Reproduce:**

```
cd src
python predict_stack.py gpr_compact,lgbm_base,tfidf_all,ord_compact eval blend4
# -> submissions/eval_blend4/{predictions.csv,submission.zip}
```

Use `test` instead of `eval` once `test.csv` is released. Full results table including the augmentation and richer-feature experiments: [RESULTS.md](RESULTS.md).
