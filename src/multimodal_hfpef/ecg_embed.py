"""ECG foundation models (frozen): read 12-lead ECGs, preprocess, compute embeddings.

Two pretrained models, each with the preprocessing of its original code:
    ECGFounder  (Li et al., NEJM AI 2025; github.com/PKUDigitalHealth/ECGFounder, MIT)
        1-D CNN (Net1D, src/multimodal_hfpef/net1d.py), trained supervised on 10.8M ECGs of the
        Harvard-Emory ECG Database (150 ECG diagnoses). Input: 12 x 5000 (10 s at 500 Hz),
        50 Hz notch + 0.67-40 Hz Butterworth band-pass + median-filter baseline removal,
        z-score over the whole ECG. Outputs: 1024-d embedding + 150 diagnosis probabilities.
    HuBERT-ECG  (Coppola et al. 2024; github.com/Edoar-do/HuBERT-ECG, CC BY-NC 4.0)
        Transformer, self-supervised on 9.1M ECGs. Input: 0.05-47 Hz FIR band-pass, min-max
        scaling to [-1, 1] per lead, 5-s window, 12 leads concatenated and decimated to 100 Hz
        (6000 values). Output: 768-d embedding (mean over time), averaged over the two 5-s halves.
Neither model saw MIMIC-IV during pretraining.
The weights are downloaded once from Hugging Face at a fixed revision (configs/ecg_embed_*.yaml).
"""

import json
import re
from pathlib import Path

import numpy as np
import torch
import wfdb
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from scipy.signal import butter, decimate, filtfilt, firwin, iirnotch, medfilt, resample
from transformers import HubertConfig, HubertModel

from multimodal_hfpef.net1d import Net1D

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ECGFOUNDER_LABELS = Path(__file__).with_name("ecgfounder_labels.txt")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_wfdb_ecg(record: str | Path) -> tuple[np.ndarray, int, int]:
    """Read a WFDB record -> (signal 12 x n in the LEADS order, sampling rate, n leads with NaN).
    NaN values (lead dropouts) are set to 0, as in the ECGFounder code."""
    sig, meta = wfdb.rdsamp(str(record))
    names = [n.lower() for n in meta["sig_name"]]
    x = sig[:, [names.index(lead.lower()) for lead in LEADS]].T.astype(np.float64)
    n_nan = int(np.isnan(x).any(axis=1).sum())
    return np.nan_to_num(x), int(meta["fs"]), n_nan


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Crop (keep the start) or right-pad with zeros to n samples."""
    return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))


def to_rate(x: np.ndarray, fs: int, target: int) -> np.ndarray:
    return x if fs == target else resample(x, int(x.shape[1] * target / fs), axis=1)


# ---------------------------------------------------------------------------
# Preprocessing (as in each model's original code)
# ---------------------------------------------------------------------------
def preprocess_ecgfounder(x: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    """-> (12, n_samples) float32."""
    x = fix_length(to_rate(x, fs, cfg["fs"]), cfg["n_samples"])
    fs = cfg["fs"]
    b, a = iirnotch(cfg["notch_hz"], cfg["notch_q"], fs)
    x = filtfilt(b, a, x, axis=1)
    b, a = butter(cfg["bandpass_order"], cfg["bandpass_hz"], btype="bandpass", fs=fs)
    x = filtfilt(b, a, x, axis=1)
    k = int(cfg["baseline_window_s"] * fs) + 1
    k += k % 2 == 0  # median filter needs an odd window
    x = x - np.stack([medfilt(lead, k) for lead in x])
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


def preprocess_hubert(x: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    """-> (n_windows, 12 * window_samples / downsample) float32, e.g. (2, 6000)."""
    b = firwin(int(cfg["fir_order_s"] * fs), cfg["bandpass_hz"], pass_zero=False, fs=fs)
    x = filtfilt(b, [1.0], x, axis=1)
    x = fix_length(to_rate(x, fs, cfg["fs"]), cfg["n_samples"])
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    x = 2 * (x - lo) / (hi - lo + 1e-8) - 1  # min-max per lead to [-1, 1]
    win = int(cfg["window_s"] * cfg["fs"])
    windows = [x[:, i : i + win].reshape(-1) for i in range(0, x.shape[1] - win + 1, win)]
    return np.stack([decimate(w, cfg["downsample"]) for w in windows]).astype(np.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def pretrained_file(m: dict, filename: str, cache_dir: Path) -> str:
    """Path of a pretrained file (downloaded from Hugging Face once, at a fixed revision)."""
    return hf_hub_download(m["repo_id"], filename, revision=m["revision"], cache_dir=cache_dir)


def load_ecgfounder(m: dict, cache_dir: Path, device: str) -> Net1D:
    model = Net1D(**m["architecture"], return_features=True)
    # The checkpoint also holds the optimizer state with numpy scalars (saved with numpy 1.x
    # names). Allow only these numpy types; weights_only=True still blocks arbitrary code.
    numpy_ok = [
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        (np.dtype, "numpy.dtype"),
        *(getattr(np.dtypes, n) for n in np.dtypes.__all__ if n.endswith("DType")),
    ]
    with torch.serialization.safe_globals(numpy_ok):
        ckpt = torch.load(
            pretrained_file(m, m["weights"], cache_dir), map_location="cpu", weights_only=True
        )
    state = ckpt.get("state_dict", ckpt)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_hubert(m: dict, cache_dir: Path, device: str) -> HubertModel:
    """HuBERT-ECG = transformers' HubertModel + pretraining heads (not needed for embeddings),
    so the standard HubertModel is used and the extra head weights are ignored."""
    with open(pretrained_file(m, "config.json", cache_dir)) as f:
        conf = json.load(f)
    for k in ["auto_map", "architectures", "model_type", "ensemble_length", "vocab_sizes"]:
        conf.pop(k, None)
    model = HubertModel(HubertConfig(**conf))
    state = load_file(pretrained_file(m, m["weights"], cache_dir))
    missing, unexpected = model.load_state_dict(state, strict=False)
    heads = ("final_proj.", "label_embedding.")
    if missing or any(not k.startswith(heads) for k in unexpected):
        raise RuntimeError(f"HuBERT-ECG weights do not match: {missing=} {unexpected=}")
    return model.to(device).eval()


@torch.inference_mode()
def embed_ecgfounder(model: Net1D, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """x (B, 12, 5000) -> embedding (B, 1024), diagnosis probabilities (B, 150)."""
    logits, feats = model(x)
    return feats.float().cpu().numpy(), torch.sigmoid(logits).float().cpu().numpy()


@torch.inference_mode()
def embed_hubert(model: HubertModel, x: torch.Tensor) -> np.ndarray:
    """x (B, n_windows, 6000) -> embedding (B, 768): mean over time, then over windows."""
    b, w, n = x.shape
    h = model(input_values=x.reshape(b * w, n)).last_hidden_state.mean(dim=1)
    return h.reshape(b, w, -1).mean(dim=1).float().cpu().numpy()


def ecgfounder_label_columns() -> list[str]:
    """Column names for the 150 ECGFounder diagnoses, e.g. ecgf_dx_atrial_fibrillation."""
    names = [ln.strip() for ln in ECGFOUNDER_LABELS.read_text().splitlines() if ln.strip()]
    cols = ["ecgf_dx_" + re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_") for n in names]
    if len(set(cols)) != len(cols):
        raise ValueError("ECGFounder label names are not unique after cleaning")
    return cols
