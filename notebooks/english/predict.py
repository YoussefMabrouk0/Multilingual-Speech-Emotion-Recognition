"""Inference definitions match sections 1 and 2 of the standalone notebook."""

import pandas as pd
from torch import nn
from hmmlearn.hmm import GaussianHMM
from scipy.special import softmax

# Keys are the third field of the RAVDESS filename. The values are our training targets.
# This project groups Calm and Neutral into one class. We retain recordings from both
# source codes and train seven outputs. The same mapping applies to every split.
CODES = {
    1: "neutral",  # RAVDESS 01 = Neutral
    2: "neutral",  # RAVDESS 02 = Calm, intentionally merged into Neutral
    3: "happiness",
    4: "sadness",
    5: "anger",
    6: "fear",
    7: "disgust",
    8: "surprise",
}
LABEL_MAP = {f"{code:02d}": target for code, target in CODES.items()}
CLASSES = sorted(set(CODES.values()))  # Fixed order for targets, score columns and reports.
assert len(CLASSES) == 7 and CODES[1] == CODES[2] == "neutral"
NAMES = ["RNN", "LSTM", "GRU", "Transformer"]


import os, json, math, hashlib, zipfile
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import soxr

ENCODER_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
LAYERS = (6, 9, 11, 12)
SEQUENCE_LAYER = 9
FRAMES_PER_STEP = 5
RIDGE_TEMPERATURE_SCALE = 6.0
FEATURE_SPEC = dict(
    sample_rate=16000,
    sequence_layer=SEQUENCE_LAYER,
    frames_per_step=FRAMES_PER_STEP,
    preprocessing="mono-trim40dB-context100ms-normalize-v1",
    ridge_scale=RIDGE_TEMPERATURE_SCALE,
)


def get_backbone(directory=None):
    """Fetch only the pinned config and safe tensor file. Verify both before use."""
    import urllib.request
    import tempfile

    hashes = {
        "config.json": "c0962c3d1f065972bbebbba0bbffb8016ef4e9aae4a9b07e5fec22f770d2cddb",
        "model.safetensors": "efa5ac1a13b2d2f42182738e44794b1eb4c0cdd221a8b4ae11304c3a5f5fae95",
    }
    folder = Path(directory) if directory else Path.home() / ".cache" / "ser" / REVISION
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in hashes.items():
        path = folder / name
        if not path.exists():
            if directory:
                raise FileNotFoundError(
                    f"Missing {path}. Omit the local encoder argument for automatic download."
                )
            url = f"https://huggingface.co/{ENCODER_ID}/resolve/{REVISION}/{name}"
            print("Fetching", name, flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                file = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=180) as stream, file.open("wb") as dest:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        dest.write(chunk)
                with file.open("rb") as fh:
                    if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                        raise ValueError(f"Download did not match expected weights for {name}")
                file.replace(path)
        with path.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file at {path}. Check encoder revision.")
    return folder


def load_encoder(device="cpu", directory=None):
    from transformers import Wav2Vec2Model

    model, info = Wav2Vec2Model.from_pretrained(
        str(get_backbone(directory)),
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError(f"Check encoder weights: {info}")
    return model.eval().requires_grad_(False).to(device)


def read_audio(path):
    with sf.SoundFile(path) as f:
        if not 0.15 <= len(f) / f.samplerate <= 8:
            raise ValueError("Use one WAV utterance of 0.15–8 seconds.")
        a = f.read(dtype="float32", always_2d=True).mean(1)
        sr = f.samplerate
    sample_rate = FEATURE_SPEC["sample_rate"]
    if sr != sample_rate:
        a = soxr.resample(a, sr, sample_rate, quality="HQ")
    if not np.isfinite(a).all() or np.std(a) < 1e-6:
        raise ValueError("Invalid or silent audio.")
    # Restrict the cut to the quiet ends, leaving context around all active frames.
    power = np.mean(np.pad(a * a, (0, -len(a) % 320)).reshape(-1, 320), axis=1)
    active = np.flatnonzero(power >= power.max() * 1e-4)
    a = a[max(0, (active[0] - 5) * 320) : (active[-1] + 6) * 320]
    return ((a - a.mean()) / np.sqrt(a.var() + 1e-7)).astype("float32")


@torch.inference_mode()
def encode_batch(encoder, waves):
    device = next(encoder.parameters()).device
    sizes = torch.tensor(list(map(len, waves)), device=device)
    values = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(w) for w in waves], batch_first=True
    ).to(device)
    mask = torch.arange(values.shape[1], device=device)[None, :] < sizes[:, None]
    states = encoder(values, attention_mask=mask.long(), output_hidden_states=True).hidden_states
    for kernel, stride in zip(encoder.config.conv_kernel, encoder.config.conv_stride):
        sizes = (sizes - kernel) // stride + 1
    output = []
    for i, s in enumerate(sizes.tolist()):
        z = torch.stack([states[k][i, :s] for k in LAYERS])
        stats = torch.cat((z.mean(1), z.std(1, unbiased=False)), dim=1)
        # The sequence models retain time order. Ridge uses the utterance statistics above.
        sequence = z[LAYERS.index(SEQUENCE_LAYER)]
        seq = torch.nn.functional.avg_pool1d(
            sequence.T[None], kernel_size=FRAMES_PER_STEP, stride=FRAMES_PER_STEP, ceil_mode=True
        )[0].T
        output.append((stats.cpu().numpy(), seq.contiguous().cpu().numpy()))
    return output


def feature_bank(encoder, paths, ids, cache, batch_size=12):
    # Avoid reusing a cache created with a different encoder or pooling rule.
    signature = json.dumps([ENCODER_ID, REVISION, LAYERS, FEATURE_SPEC], sort_keys=True)
    cache = Path(cache) / ("speech-" + hashlib.sha256(signature.encode()).hexdigest()[:16])
    cache.mkdir(parents=True, exist_ok=True)
    stats, seq = {}, {}
    pending = []
    for i, key in enumerate(ids):
        fn = cache / (key + ".npz")
        if fn.is_file():
            try:
                with np.load(fn, allow_pickle=False) as data:
                    x, q = data["stats"], data["seq"]
                if (
                    x.shape == (4, 2048)
                    and q.ndim == 2
                    and q.shape[1] == 1024
                    and len(q) > 0
                    and np.isfinite(x).all()
                    and np.isfinite(q).all()
                ):
                    stats[i], seq[i] = x, q
                    continue
            except (ValueError, OSError, EOFError, KeyError, zipfile.BadZipFile):
                pass
        pending.append((i, read_audio(paths[i])))
    pending.sort(key=lambda t: len(t[1]))
    for j in range(0, len(pending), batch_size):
        chunk = pending[j : j + batch_size]
        values = encode_batch(encoder, [v for _, v in chunk])
        for (i, _), (x, q) in zip(chunk, values):
            if not np.isfinite(x).all() or not np.isfinite(q).all():
                raise FloatingPointError(paths[i])
            stats[i], seq[i] = x, q
            fn = cache / (ids[i] + ".npz")
            tmp = fn.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(f, stats=x, seq=q)
            tmp.replace(fn)
        if j % (batch_size * 6) == 0 or j + batch_size >= len(pending):
            print("Encoded", min(j + batch_size, len(pending)), "/", len(pending), flush=True)
    return np.stack([stats[i] for i in range(len(ids))]), [seq[i] for i in range(len(ids))]


def project_frames(frames, mean, scale, projection):
    z = ((frames - mean) @ projection.T) / scale
    return np.clip(z, -8, 8).astype("float32")


class SpeechNet(nn.Module):
    def __init__(self, kind, dim, k, hp):
        super().__init__()
        h = hp["hidden"]
        self.kind = kind
        self.proj = nn.Sequential(nn.Linear(dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.12))
        if kind == "Transformer":
            pos = torch.arange(1024)[:, None] * torch.exp(
                -math.log(10000) * torch.arange(0, h, 2) / h
            )
            self.register_buffer("pos", torch.stack([pos.sin(), pos.cos()], dim=-1).flatten(1))
            layer = nn.TransformerEncoderLayer(
                h, 4, 2 * h, 0.15, activation="gelu", batch_first=True
            )
            self.core = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            width = h
        else:
            self.core = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](
                h, h, bidirectional=True, batch_first=True
            )
            width = h * 2
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width), nn.Dropout(hp["dropout"]), nn.Linear(2 * width, k)
        )

    def forward(self, x, lengths):
        mask = torch.arange(x.size(1), device=x.device)[None, :] >= lengths.to(x.device)[:, None]
        z = self.proj(x)
        if self.kind == "Transformer":
            z = self.core(z + 0.2 * self.pos[: z.size(1)], src_key_padding_mask=mask)
        else:
            packed = nn.utils.rnn.pack_padded_sequence(
                z, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            z, _ = self.core(packed)
            z, _ = nn.utils.rnn.pad_packed_sequence(z, batch_first=True, total_length=x.size(1))
        z = z.masked_fill(mask[:, :, None], 0.0)
        count = lengths.to(z.device)[:, None]
        mean = z.sum(1) / count
        std = (z.square().sum(1) / count - mean.square()).clamp_min(1e-6).sqrt()
        return self.head(torch.cat([mean, std], dim=1))


def batch_of(sequences, device):
    lengths = torch.tensor([len(x) for x in sequences], dtype=torch.long)
    x = nn.utils.rnn.pad_sequence([torch.from_numpy(a) for a in sequences], batch_first=True)
    return x.to(device), lengths


@torch.inference_mode()
def logits(net, sequences, batch_size=32):
    net.eval()
    device = next(net.parameters()).device
    outputs = [
        net(*batch_of(sequences[i : i + batch_size], device)).cpu().numpy()
        for i in range(0, len(sequences), batch_size)
    ]
    out = np.concatenate(outputs)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite network scores")
    return out


def hmm_scores(models, xs):
    out = np.array([[m.score(x) / len(x) for m in models] for x in xs])
    if not np.isfinite(out).all():
        raise FloatingPointError("Invalid HMM score")
    return out


def hmm_arrays(models):
    return dict(
        start=np.stack([m.startprob_ for m in models]),
        trans=np.stack([m.transmat_ for m in models]),
        means=np.stack([m.means_ for m in models]),
        var=np.stack([np.diagonal(m.covars_, axis1=-2, axis2=-1) for m in models]),
    )


def restore_hmms(p):
    models = []
    for a, b, c, d in zip(p["start"], p["trans"], p["means"], p["var"]):
        m = GaussianHMM(n_components=len(a), covariance_type="diag")
        m.n_features = c.shape[1]
        m.startprob_, m.transmat_, m.means_, m.covars_ = a, b, c, d
        models.append(m)
    return models


def row_features(stats, center, scale, blocks):
    x = np.clip((stats - center) / scale, -6.0, 6.0)[:, blocks, :].astype("float64")
    x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    # Use the exact same feature precision during fitting, validation and deployment.
    return (x.reshape(len(x), -1) / math.sqrt(len(blocks))).astype(np.float32)


def gram(a, b, gamma):
    # Accumulate dot products in double precision for the linear solve.
    dot = np.clip(np.matmul(a, b.T, dtype=np.float64), -1.0, 1.0)
    return dot if gamma == 0 else np.exp(-gamma * (1 - dot))


def ridge_scores(params, stats):
    x = row_features(stats, params["mu"], params["sd"], params["blocks"])
    raw = gram(x, params["ref"], float(params["gamma"])) @ params["coef"]
    return softmax(raw * RIDGE_TEMPERATURE_SCALE, axis=1)


def load_run(folder, device="cpu"):
    folder = Path(folder)
    spec = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if (
        spec["schema"] != 4
        or spec["feature_spec"] != FEATURE_SPEC
        or spec["revision"] != REVISION
        or spec["encoder"] != ENCODER_ID
        or tuple(spec["pooled_layers"]) != LAYERS
        or spec["classes"] != CLASSES
        or spec["label_map"] != LABEL_MAP
        or spec["hp"]["num_classes"] != len(CLASSES)
    ):
        raise ValueError("Check the v4 feature settings, label order and encoder revision.")
    with np.load(folder / "normalization.npz", allow_pickle=False) as d:
        mean, scale, projection = d["mean"], d["scale"], d["projection"]
    if scale.min() <= 0 or not all(np.isfinite(v).all() for v in (mean, scale, projection)):
        raise ValueError("Invalid preprocessing parameters")
    if len(scale) != spec["hp"]["pca_dim"] or projection.shape != (len(scale), len(mean)):
        raise ValueError("PCA dimensions do not match the saved configuration")
    models = {}
    for name in NAMES:
        net = SpeechNet(name, len(scale), len(spec["classes"]), spec["hp"])
        net.load_state_dict(
            torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        )
        models[name] = net.to(device).eval()
    with np.load(folder / "HMM.npz", allow_pickle=False) as d:
        models["HMM"] = restore_hmms(d)
    with np.load(folder / "ridge.npz", allow_pickle=False) as d:
        models["KernelRidge"] = dict(d)
    ridge = models["KernelRidge"]
    if (
        [LAYERS[b] for b in ridge["blocks"]] != spec["selected"]["KernelRidge"]["layers"]
        or float(ridge["gamma"]) != spec["selected"]["KernelRidge"]["gamma"]
        or ridge["ref"].dtype != np.float32
        or ridge["coef"].shape != (len(ridge["ref"]), len(CLASSES))
        or len(models["HMM"]) != len(CLASSES)
        or any(m.n_components != spec["selected"]["HMM"] for m in models["HMM"])
    ):
        raise ValueError("Saved models disagree with the validation settings")
    return spec, mean, scale, models, projection


def predict_scores(bundle, sequences, statistics):
    spec, _, _, models, _ = bundle
    out = {
        name: softmax(logits(models[name], sequences, spec["hp"]["batch"]), axis=1)
        for name in NAMES
    }
    out["NeuralMean"] = np.mean(list(out.values()), axis=0)
    out["KernelRidge"] = ridge_scores(models["KernelRidge"], statistics)
    out["Fusion"] = (out["KernelRidge"] + out["NeuralMean"]) / 2
    out["HMM"] = hmm_scores(models["HMM"], sequences)
    return out


def predict_features(bundle, frames, statistics):
    """Apply the saved training transform to validation, test or new speech."""
    _, mean, scale, _, projection = bundle
    if not len(frames) or len(frames) != len(statistics):
        raise ValueError("Each utterance needs matching sequence and pooled features")
    sequences = [project_frames(q, mean, scale, projection) for q in frames]
    return predict_scores(bundle, sequences, statistics)


def predict_file(bundle, encoder, filename):
    spec = bundle[0]
    stats, frames = encode_batch(encoder, [read_audio(filename)])[0]
    scores = predict_features(bundle, [frames], stats[None])
    return pd.DataFrame(
        [
            dict(
                model=name,
                prediction=spec["classes"][int(value[0].argmax())],
                score=float(value[0].max()),
                units="log likelihood / step" if name == "HMM" else "uncalibrated score",
            )
            for name, value in scores.items()
        ]
    ).set_index("model")


def selected_model(folder):
    record = json.loads((Path(folder) / "selection.json").read_text(encoding="utf8"))
    ranking = record["val_macro_f1"]
    choice = record["selected_by_val_macro_f1"]
    if choice != max(ranking, key=ranking.get):
        raise ValueError("Selected model does not match validation macro-F1")
    return choice


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Classify one speech WAV using the trained seven-class models."
    )
    parser.add_argument("wav", type=Path)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "trained")
    parser.add_argument(
        "--encoder",
        type=Path,
        default=None,
        help="Local config.json and model.safetensors directory",
    )
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_run(args.run, device)
    encoder = load_encoder(device, args.encoder)
    table = predict_file(models, encoder, args.wav)
    best = selected_model(args.run)
    print(f"Validation selection: {best} | Prediction: {table.loc[best, 'prediction']}")
    print(table.round(4).to_string())
