# Multilingual Speech Emotion Recognition

NLP course project • January 7, 2027

How well do speech emotion classifiers generalize to new speakers across English, Egyptian Arabic, Italian and Egyptian Arabic–English code-switching?

## Implementation plan

Use mono audio at 16 kHz. Extract 20 MFCCs per frame with a 25 ms window and 10 ms hop. Preserve valid sequence lengths. Split by speaker before fitting any normalization. Keep each person's recordings in the same split across all languages.

Compare vanilla RNN, LSTM, GRU and class-specific Gaussian HMMs on the same recordings. Prioritize GRU and LSTM. Consider a Transformer after the four required models have been evaluated.

## Experiments

1. Train and evaluate within each language on separate speakers.
2. Evaluate the English model on held-out Egyptian English, Arabic, mixed speech and Italian.
3. Train on pooled training speakers and evaluate each language separately.
4. Study acted vocal stress on the custom eight-class dataset.

Select checkpoints by validation macro-F1. Report test accuracy, macro-F1, per-class recall, confusion matrices and inference time. Compare performance on the same held-out speakers and document recording differences between datasets.

See [data setup](data/README.md), [shared labels](configs/labels.json) and [workflow](CONTRIBUTING.md). This initial repository contains the project structure and experiment plan. Training and evaluation are upcoming milestones.
