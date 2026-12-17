# Experiment: open-LLM judge + LLM embeddings (stack CV 0.9148, not submitted)

Not a version: it did not beat the stack without it, so it was not submitted.

**What it adds:** Qwen3-8B (4-bit, Colab T4) as a zero-shot judge (score from digit probabilities) and its hidden-state embeddings as features.

| Component | CV QWK |
|---|---|
| Raw zero-shot LLM score (holistic prompt / language prompt) | 0.52 / 0.33 |
| Ridge on LLM embeddings | 0.906 to 0.909 |
| GPR + LLM features | 0.912 |
| Stack **with** LLM components | 0.9148 |
| Stack **without** LLM components | 0.9158 |

Conclusion: a zero-shot open LLM adds nothing over the feature and XLM-R stack on this data.
