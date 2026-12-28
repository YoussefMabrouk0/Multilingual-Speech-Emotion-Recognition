# Historical multilingual evaluation

The historical_summary.csv files in arabic, italian, english and comparison contain 48 accuracy records reconstructed from the supplied audit/multilingual_recomputed.csv (seed 0). Arabic here means Moroccan Arabic, not Egyptian Arabic. Experiment 1 is within-language; experiment 2 is English transfer; experiment 3 is pooled training. Moroccan monolingual uses four classes, other experiments seven output classes. The historical English test has 208 clips, unlike the optimized English test (240 clips). Do not treat these as directly controlled comparisons. Original multilingual training code and raw reports/plots are not included in this commit. No training was rerun.

The English CPU summary is from SpeechEmotion_Complete.zip trained/summary.csv; the GPU run is in PR #1. KernelRidge was selected by validation macro-F1, not by test accuracy.
