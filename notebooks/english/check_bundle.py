"""Check both runs without internet. Optionally test raw WAV files with --wav-root and --encoder."""

from pathlib import Path
import ast
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]


def verify_shared_code():
    """Compare executable definitions, ignoring comments and formatting."""
    notebook = json.loads((ROOT / "SpeechEmotion_Fixed.ipynb").read_text(encoding="utf8"))
    notebook_code = "\n\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )

    def definitions(source):
        result = {}
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if not name.isupper():
                    continue
            else:
                continue
            if name in result:
                raise ValueError(f"Duplicate definition of {name}")
            result[name] = ast.dump(node)
        return result

    standalone = definitions((ROOT / "predict.py").read_text(encoding="utf8"))
    training = definitions(notebook_code)
    required = {
        "CODES",
        "LABEL_MAP",
        "CLASSES",
        "NAMES",
        "FEATURE_SPEC",
        "LAYERS",
        "encode_batch",
        "read_audio",
        "SpeechNet",
        "project_frames",
        "ridge_scores",
        "predict_features",
        "predict_file",
        "predict_scores",
        "selected_model",
        "load_run",
    }
    assert required <= standalone.keys()
    for name, body in standalone.items():
        assert training.get(name) == body, f"Notebook and predictor disagree on {name}"
    print("Verified shared code and settings for the notebook and predictor.")


def verify(folder):
    config = json.loads((folder / "config.json").read_text())
    assert (
        config["classes"] == CLASSES
        and config["label_map"]["01"] == config["label_map"]["02"] == "neutral"
    )
    m = pd.read_csv(folder / "manifest.csv").set_index("clip")
    assert m.index.is_unique and m.sha256.is_unique
    assert m.groupby("speaker").split.nunique().max() == 1
    assert m.groupby("split").speaker.nunique().to_dict() == dict(train=16, val=4, test=4)
    assert m.groupby("split").size().to_dict() == dict(train=960, val=239, test=240)
    assert (m.used_for_fit == (m.split == "train")).all()
    assert m.emotion.eq("neutral").sum() == 288 and set(m.emotion) == set(CLASSES)
    assert [config["label_map"][k.split("-")[2]] for k in m.index] == m.emotion.tolist()
    summary = pd.read_csv(folder / "summary.csv").set_index("model")
    choice = json.loads((folder / "selection.json").read_text())["selected_by_val_macro_f1"]
    assert (
        summary.selected.sum() == 1
        and summary.validation_macro_f1.idxmax() == choice == summary.index[summary.selected][0]
    )
    for split in ["val", "test"]:
        preds = pd.read_csv(folder / f"{split}_predictions.csv").set_index("clip")
        assert set(preds.index) == set(m.index[m.split == split]) and preds.index.is_unique
        assert preds.emotion.equals(m.loc[preds.index, "emotion"])
        assert preds.speaker.equals(m.loc[preds.index, "speaker"])
        for name, row in summary.iterrows():
            assert set(preds[name]) <= set(CLASSES)
            cm = (
                pd.crosstab(preds.emotion, preds[name])
                .reindex(index=CLASSES, columns=CLASSES, fill_value=0)
                .to_numpy()
            )
            f = (2 * cm.diagonal() / (cm.sum(1) + cm.sum(0))).mean()
            if split == "test":
                saved = pd.read_csv(folder / f"cm_{name}.csv", index_col=0)
                assert list(saved.columns) == list(saved.index) == CLASSES
                np.testing.assert_array_equal(cm, saved.to_numpy())
                np.testing.assert_allclose(
                    [f, cm.trace() / cm.sum(), (cm.diagonal() / cm.sum(1)).mean()],
                    [row.test_macro_f1, row.test_accuracy, row.test_uar],
                )
            else:
                np.testing.assert_allclose(f, row.validation_macro_f1)
                if "validation_accuracy" in row:
                    np.testing.assert_allclose(cm.trace() / cm.sum(), row.validation_accuracy)
    print(
        "Verified",
        folder.name,
        "split, seven labels, validation choice, predictions and metrics",
    )
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wav-root", type=Path, help="Optional extracted RAVDESS speech directory")
    p.add_argument("--encoder", type=Path)
    p.add_argument("--run", type=Path, help="Optional full run with local checkpoints for model tests")
    args = p.parse_args()
    if not __debug__:
        p.error("Run with Python assertions enabled")
    if args.wav_root and not args.run:
        p.error("--wav-root requires --run with local checkpoints")
    reports = ROOT.parents[1] / "results" / "english"
    run = args.run or reports
    verify_shared_code()
    data = verify(run)
    baseline = verify(reports / "mfcc")
    pd.testing.assert_frame_equal(data.sort_index(), baseline[data.columns].sort_index())
    if not args.run:
        scores = pd.read_csv(run / "summary.csv", index_col="model").test_accuracy
        mfcc = pd.read_csv(reports / "mfcc" / "summary.csv", index_col="model").test_accuracy
        pairs = pd.read_csv(run / "comparison.csv", index_col="model")
        assert pairs.index.is_unique and set(pairs.index) == set(scores.index)
        assert set(pairs.MFCC.dropna().index) == set(mfcc.index)
        np.testing.assert_allclose(pairs.Wav2Vec2, scores.loc[pairs.index])
        np.testing.assert_allclose(pairs.MFCC, mfcc.reindex(pairs.index))
        np.testing.assert_allclose(pairs["Change (pp)"], ((scores - mfcc) * 100).reindex(pairs.index))
        print("Verified matching manifests and MFCC comparison. Use --run for local checkpoint tests.")
        raise SystemExit(0)

    import torch
    from predict import load_run, load_encoder, predict_file, logits, NAMES, selected_model

    torch.set_num_threads(2)
    selection = selected_model(run)
    assert selection in pd.read_csv(run / "summary.csv").query("selected == True").model.values
    bundle = load_run(run)
    rng = np.random.default_rng(17)
    x, z = [rng.normal(size=(n, len(bundle[2]))).astype("float32") for n in [14, 28]]
    for name in NAMES:
        a = logits(bundle[3][name], [x])[0]
        b = logits(bundle[3][name], [x, z])[0]
        np.testing.assert_allclose(a, b, atol=1e-4)
    print("Verified shared manifest, model reload and padding masks.")
    if args.wav_root:
        encoder = load_encoder(directory=args.encoder)
        test = pd.read_csv(run / "test_predictions.csv").set_index("clip")
        paths = {p.name: p for p in args.wav_root.rglob("*.wav")}
        for code in ["01", "02", "03", "04", "05", "06", "07", "08"]:
            key = next(k for k in test.index if k.split("-")[2] == code)
            output = predict_file(bundle, encoder, paths[key])
            assert output.prediction.to_dict() == test.loc[key, output.index].to_dict()
        print("All eight source codes reproduced the saved test decisions.")
