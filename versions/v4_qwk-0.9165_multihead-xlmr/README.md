# v4: multi-head XLM-R large + feature stack (Codabench eval QWK 0.9165)

**Score:** 0.9165 on the Codabench eval set (MAE 0.528). Stack CV 0.9157 ± 0.014.

**Model:** XLM-R large fine-tuned on overlapping 510-token chunks with three heads (Huber regression, CORN ordinal, soft-QWK classification) plus trait heads and handcrafted-feature fusion. The final stack is `lgbm_all + gpr_rich + mh_corn` (NNLS), then stretch and Powell-optimised cut points. OOF QWK of the heads alone: CORN 0.874, classification 0.847, regression 0.807.

**Settings:** 1 seed, 6 epochs, loss weights reg/corn/qwk 0.4/0.3/0.3, Huber delta 0.1.

**Run:** open [nesa_multihead_xlmr.ipynb](nesa_multihead_xlmr.ipynb) in Colab with a GPU, upload the data, Run all.
