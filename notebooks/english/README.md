# English speech emotion recognition

[Training notebook](SpeechEmotion_Fixed.ipynb) · [GPU results](../../results/english/) · [MFCC baseline](../../results/english/mfcc/)

The model receives a spoken utterance and predicts anger, disgust, fear, happiness, neutral, sadness or surprise. RAVDESS codes 01 (neutral) and 02 (calm) both map to neutral before splitting the data. The classifiers receive audio features only.

## Which scores to use

The [summary](../../results/english/summary.csv) and charts below come from the full GPU run `full_20261226T212315Z_f99c06`. The notebook is the original 34-cell file. Its embedded chart, final table and the environment-tested file document an earlier CPU run. The [GPU configuration](../../results/english/config.json) records the versions used for the published results.

![Test accuracy for the English baseline and full GPU run](../../results/english/comparison.png)

The split contains 960 training clips from 16 speakers, 239 validation clips from four speakers and 240 test clips from four more speakers. Across the six methods with an MFCC baseline, the mean accuracy gain was 20.42 percentage points. This comparison measures the whole system, including transfer learning. KernelRidge and Fusion have no matching MFCC score.

## Verify the published results

From the repository root, run the following commands with Python assertions enabled.

```bash
python -m pip install numpy pandas
python notebooks/english/check_bundle.py
```

The check compares the notebook and prediction code, checks that speakers stay in one partition, and recomputes scores and confusion matrices from the predictions. It also verifies the shared manifest and comparison table. It needs no audio or model downloads.

## Train and predict

1. Install the dependencies with `python -m pip install -r notebooks/english/requirements.txt`. Open the notebook and set `DATA` to the RAVDESS speech archive or extracted directory. The notebook also supports downloading the data.
2. Run all cells in order in full mode. The frozen encoder downloads on first use. The export cell writes a ZIP alongside the run directory under `ser_runs/`.
3. Supply that complete local run directory to the predictor. Replace both example paths with your own.

```bash
python notebooks/english/predict.py clip.wav --run /path/to/full_run
python notebooks/english/check_bundle.py --run /path/to/full_run
```

The repository excludes audio, model weights and fitted feature arrays. The notebook's inference-only example assumes a local checkpoint bundle. The [MFCC predictor](mfcc/predict.py) likewise needs its own original baseline checkpoints. The separate [audit script](audit_results.py) reads older multilingual and smoke-test archives. Use the check above for this English experiment.

## Model selection

The sequence models use pooled layer 9 features and an 80-dimensional PCA fitted on training speakers. NeuralMean averages the probabilities of the RNN, LSTM, GRU and Transformer. The Gaussian HMM is evaluated separately. KernelRidge uses utterance-level statistics from the encoder. Fusion combines the neural mean with scaled ridge scores. The [validation ranking](../../results/english/selection.json) determines the default predictor before testing.

## Attribution and usage

- [RAVDESS](https://zenodo.org/records/1188976), Livingstone and Russo (2018), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Speech mirror](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio). This project deduplicates audio, combines two source codes, and derives features and model parameters.
- [audEERING Wav2Vec2 emotion encoder](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim), revision `6eba34a2485ea31cb03600241787c3a5edab8626`, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The encoder is frozen and fetched separately.
