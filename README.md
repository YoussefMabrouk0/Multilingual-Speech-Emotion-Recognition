# Multilingual Speech Emotion Recognition

How well do speech emotion classifiers generalize to new speakers across English, Egyptian Arabic, Italian and Egyptian Arabic–English code-switching?

## English results

The [English notebook](notebooks/english/SpeechEmotion_Fixed.ipynb) classifies emotion directly from speech. The full GPU run uses a frozen Wav2Vec2 encoder and a seven-class RAVDESS split with separate speakers for training, validation and testing. The earlier MFCC baseline uses the same recordings.

| System | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| MFCC Transformer, baseline selection | 60.92% | 48.75% | 47.90% |
| Wav2Vec2 KernelRidge, validation selection | **86.99%** | 73.75% | 73.07% |
| Wav2Vec2 Fusion, highest test accuracy | 85.37% | **74.58%** | 74.15% |

KernelRidge classified 177 of 240 test clips correctly. Fusion classified 179 correctly. Model selection was fixed before testing. These results cover acted English speech only. The notebook's saved output shows an earlier CPU run.

[Run the experiment](notebooks/english/README.md) · [Full GPU results](results/english/summary.csv) · [MFCC comparison](results/english/comparison.png) · [Confusion matrices](results/english/confusions.png) · [Learning curves](results/english/learning_curves.png)

## Original multilingual experiment plan

Use mono audio at 16 kHz. Extract 20 MFCCs per frame with a 25 ms window and 10 ms hop. Preserve valid sequence lengths. Split by speaker before fitting any normalization. Keep each person's recordings in the same split across all languages.

Compare vanilla RNN, LSTM, GRU and class-specific Gaussian HMMs on the same recordings. Prioritize GRU and LSTM. Consider a Transformer after the four required models have been evaluated.

### Planned experiments

1. Train and evaluate within each language on separate speakers.
2. Evaluate the English model on held-out Egyptian English, Arabic, mixed speech and Italian.
3. Train on pooled training speakers and evaluate each language separately.
4. Study acted vocal stress on the custom eight-class dataset.

Select checkpoints by validation macro-F1. Report test accuracy, macro-F1, per-class recall, confusion matrices and inference time. Compare performance on the same held-out speakers and document recording differences between datasets.

See [data setup](data/README.md), [shared labels](configs/labels.json) and [workflow](CONTRIBUTING.md).
