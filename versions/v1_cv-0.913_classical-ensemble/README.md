# v1: classical feature ensemble (CV QWK 0.913)

**Score:** 0.913 ± 0.016 QWK in 5x repeated stratified 5-fold CV on train (nested thresholds). Submitted to the Codabench eval phase as the first baseline; it is a cross-validation number, not a leaderboard number.

**Model:** ensemble of feature ridge, SVR, LightGBM and character TF-IDF + features, with QWK cut points fitted on inner-fold OOF predictions. Length alone already reaches 0.890.

**Reproduce** (put `train.csv`, `eval.csv` in `~/data` or set `NESA_DATA`):

```
pip install -r requirements.txt
cd src
python run_classical.py               # CV for every classical method -> results/cv_results.jsonl
python predict.py ens_classical eval  # -> submissions/eval_ens_classical/
```

Code at this version: tag `v1-cv0.913`. Write-up: [FINDINGS.md](FINDINGS.md), per-method table: [cv_table.md](cv_table.md).
