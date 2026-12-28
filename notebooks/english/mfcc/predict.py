import argparse
import json
import math
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from hmmlearn.hmm import GaussianHMM
from scipy.special import softmax
from torch import nn

NAMES = ["RNN", "LSTM", "GRU", "Transformer"]


def normalize(x, center, scale):
    return ((x - center) / scale).astype("float32")


def reduce_time(x, stride):
    starts = np.arange(0, len(x), stride)
    return (
        np.add.reduceat(x, starts, axis=0) / np.minimum(stride, len(x) - starts)[:, None]
    ).astype("float32")


def extract(path, cfg):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        if len(f) / sr > cfg["max_seconds"]:
            raise ValueError(f"Use one utterance of at most {cfg['max_seconds']} s: {path}")
        a = f.read(dtype="float32", always_2d=True).mean(axis=1)
    if len(a) < sr * 0.15 or not np.isfinite(a).all() or np.max(np.abs(a)) < 1e-6:
        raise ValueError(f"Silent, non-finite or too short: {path}")
    if sr != cfg["sr"]:
        a = librosa.resample(a, orig_sr=sr, target_sr=cfg["sr"], res_type="soxr_hq")
    a, _ = librosa.effects.trim(a, top_db=cfg["trim_db"], frame_length=512, hop_length=cfg["hop"])
    if len(a) < cfg["sr"] * 0.12:
        raise ValueError(f"Insufficient active audio: {path}")
    m = librosa.feature.mfcc(
        y=a,
        sr=cfg["sr"],
        n_mfcc=cfg["mfcc"],
        n_mels=cfg["mel"],
        n_fft=cfg["fft"],
        win_length=cfg["win"],
        hop_length=cfg["hop"],
    )
    x = np.concatenate([m, librosa.feature.delta(m)], axis=0).T.astype("float32")
    if not np.isfinite(x).all():
        raise ValueError(f"Invalid MFCC: {path}")
    return x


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


def load_run(folder, device="cpu"):
    folder = Path(folder)
    spec = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if spec["schema"] != 2 or spec["features"]["version"] != "speech-v2":
        raise ValueError("Expected a v2 run. Do not mix legacy checkpoints.")
    with np.load(folder / "normalization.npz", allow_pickle=False) as f:
        mean, scale = f["mean"], f["scale"]
    if np.any(scale <= 0) or not np.isfinite([mean, scale]).all():
        raise ValueError("Bad feature statistics")
    models = {}
    for name in NAMES:
        model = SpeechNet(name, len(mean), len(spec["classes"]), spec["hp"])
        model.load_state_dict(
            torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
        )
        models[name] = model.to(device).eval()
    with np.load(folder / "HMM.npz", allow_pickle=False) as p:
        models["HMM"] = restore_hmms(p)
    if len(models["HMM"]) != len(spec["classes"]):
        raise ValueError("Class count mismatch")
    return spec, mean, scale, models


def predict_scores(bundle, sequences):
    spec, _, _, models = bundle
    out = {
        name: softmax(logits(models[name], sequences, spec["hp"]["batch"]), axis=1)
        for name in NAMES
    }
    # Fixed equal-weight neural blend. HMM log densities have different units.
    out["NeuralMean"] = np.mean(list(out.values()), axis=0)
    out["HMM"] = hmm_scores(models["HMM"], sequences)
    return out


def predict_file(bundle, filename):
    spec, mean, scale, _ = bundle
    x = normalize(extract(filename, spec["features"]), mean, scale)
    values = predict_scores(bundle, [reduce_time(x, spec["hp"]["stride"])])
    rows = []
    for name, v in values.items():
        k = int(v[0].argmax())
        rows.append(
            dict(
                model=name,
                prediction=spec["classes"][k],
                score=float(v[0, k]),
                units="log likelihood/frame" if name == "HMM" else "uncalibrated softmax",
            )
        )
    return pd.DataFrame(rows).set_index("model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score one 0.15–8 second WAV with the saved RAVDESS models."
    )
    parser.add_argument("wav", type=Path)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "trained")
    args = parser.parse_args()
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    bundle = load_run(args.run)
    print("Outputs:",bundle[0]["classes"])
    print(predict_file(bundle, args.wav).round(4).to_string())
