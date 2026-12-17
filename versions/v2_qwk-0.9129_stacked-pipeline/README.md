# v2: stacked pipeline (Codabench eval QWK 0.9129)

**Score:** 0.9129 on the Codabench eval set (72 essays). Stack CV 0.914 ± 0.013.

**Model:** NNLS stack of a Gaussian-process regressor on 19 compact features (with hunspell ne_NP spell-check), fine-tuned XLM-R large and char TF-IDF + features, with tuned cut points.

**Run:** open [nesa_stacked_pipeline.ipynb](nesa_stacked_pipeline.ipynb) in Colab with a GPU, upload `train.csv` and `eval.csv` (or `test.csv`), Run all. CPU-side code for the same components: `src/features2.py`, `src/stack.py`, `src/predict_stack.py`, `src/embed.py`, `src/finetune.py`.

Also tried at this stage: GPR alone scored 0.8927 on eval (within noise for 72 essays). Details: [RESULTS.md](RESULTS.md).
