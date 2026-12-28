# Multilingual experiment results

The archive covers eight training and test combinations. Each has one run per model for RNN, LSTM, GRU, HMM, Transformer and ensemble, all with seed 0.

| Experiment | Training | Test sets | Plots |
|---|---|---|---|
| 1 | Each language separately | [English](../english/historical_summary.csv), [Italian](../italian/historical_summary.csv), [Moroccan Arabic](../arabic/historical_summary.csv) | [Within-language scores](experiment_1.png) |
| 2 | English | Italian and Moroccan Arabic | [Transfer scores](experiment_2.png) |
| 3 | All three languages | Each language separately | [Pooled scores](experiment_3.png) |

[Transfer and pooled counts](historical_summary.csv) · [Reported metrics](metrics.csv) · [Original rounded summary](summary.csv) · [Recomputed scores](audit/multilingual_recomputed.csv) · [Per-class scores](audit/multilingual_per_class.csv) · [Consistency checks](audit/consistency.csv)

## Reading the reports

Find a report by test language in [english](../english/), [italian](../italian/) or [arabic](../arabic/). Each file ending in `_seed0.json` contains a confusion matrix. The PNG with the same stem shows the corresponding plot. For example, see the [Italian ensemble report](../italian/italian_to_italian_7class_ensemble_seed0.json) and [plot](../italian/italian_to_italian_7class_ensemble_seed0.png).

The historical English set has 208 clips. Use the [separate RAVDESS comparison](../english/comparison.csv) for the 240-clip English evaluation. Only the latter split has a published Wav2Vec2 training notebook in this repository.

The Moroccan Arabic test set contains anger, happiness, sadness and neutral. Within-language training uses four outputs. Transfer and pooled training use seven. The audit averages macro-F1 over classes with test examples and also gives the zero-filled score over all output classes. Predictions outside the supported set count as errors.

The [legacy](../english/smoke/legacy_smoke.csv) and [v2](../english/smoke/v2_smoke.csv) English smoke tests check the pipeline with short runs. They are excluded from the 48 historical evaluations and the full English results.
