"""Compute frozen ECG foundation-model embeddings for the index ECGs of the label tables.

For every ECG in `label_files` (one row per ECG study; same ECG = same embedding in all label
variants), the pretrained models in `models` (ECGFounder, HuBERT-ECG; see
src/multimodal_hfpef/ecg_embed.py) are run WITHOUT training (frozen) on the GPU:
    ecgf_emb_0000..1023   ECGFounder embedding
    ecgf_dx_<diagnosis>   ECGFounder probabilities for its 150 ECG diagnoses
    hub_emb_000..767      HuBERT-ECG embedding
The models only see the ECG (no labels), so embeddings can be computed for all splits at once;
the downstream classifiers are trained on the train split only (scripts/train_baseline_mimic.py).

Output (ONE file, one row per ECG; never overwritten):
    data/processed/<output_file>                         study_id, subject_id, read_ok, features
    outputs/<date>/<time>_<run_name>[_job<id>]/embedding_summary.csv   counts (aggregate)

Run:
    1. Download the weights once (about 750 MB, login node, internet needed):
         uv run python scripts/extract_ecg_embeddings.py --config configs/ecg_embed_mimic.yaml \
             --download-only
    2. Compute embeddings on a GPU node:
         sbatch --partition=gpu --gres=gpu:1 --job-name=ecg_emb scripts/job.sh \
             scripts/extract_ecg_embeddings.py configs/ecg_embed_mimic.yaml
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from multimodal_hfpef import ecg_embed
from multimodal_hfpef.paths import MIMIC_ECG, PRETRAINED, PROCESSED
from multimodal_hfpef.run import load_config, start_run


class ECGDataset(Dataset):
    """Reads one ECG and returns the input for each model (preprocessing on CPU workers)."""

    def __init__(self, paths: list[str], cfg: dict):
        self.paths, self.cfg = paths, cfg

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        m = self.cfg["models"]
        out = {"read_ok": True, "n_nan_leads": 0}
        try:
            x, fs, n_nan = ecg_embed.read_wfdb_ecg(MIMIC_ECG / self.paths[i])
            out["n_nan_leads"] = n_nan
            if "ecgfounder" in m:
                out["ecgfounder"] = ecg_embed.preprocess_ecgfounder(x, fs, m["ecgfounder"]["prep"])
            if "hubert" in m:
                out["hubert"] = ecg_embed.preprocess_hubert(x, fs, m["hubert"]["prep"])
        except Exception as e:  # unreadable record: features stay missing (NaN)
            print(f"could not read ECG #{i}: {type(e).__name__}", file=sys.stderr)
            out["read_ok"] = False
            if "ecgfounder" in m:
                p = m["ecgfounder"]["prep"]
                out["ecgfounder"] = np.zeros((12, p["n_samples"]), np.float32)
            if "hubert" in m:
                p = m["hubert"]["prep"]
                n_win = p["n_samples"] // int(p["window_s"] * p["fs"])
                n = 12 * int(p["window_s"] * p["fs"]) // p["downsample"]
                out["hubert"] = np.zeros((n_win, n), np.float32)
        return out


def download(cfg: dict) -> None:
    for name, m in cfg["models"].items():
        files = [m["weights"]] + (["config.json"] if name == "hubert" else [])
        for f in files:
            print(name, ecg_embed.pretrained_file(m, f, PRETRAINED))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ecg_embed_mimic.yaml")
    ap.add_argument("--download-only", action="store_true", help="only fetch the weights")
    args = ap.parse_args()
    if args.download_only:
        download(load_config(args.config))
        return

    cfg, run_dir = start_run(args.config)
    out = PROCESSED / cfg["output_file"]
    if out.exists():
        raise FileExistsError(f"{out} exists. Use a new output_file name.")
    labels = pd.concat(
        [
            pd.read_csv(PROCESSED / f, dtype={"subject_id": str, "ecg_study_id": str})
            for f in cfg["label_files"]
        ]
    )
    ecgs = labels[["ecg_study_id", "subject_id", "ecg_path"]].drop_duplicates("ecg_study_id")
    ecgs = ecgs.dropna(subset=["ecg_path"]).reset_index(drop=True)
    print(f"{len(ecgs)} ECGs from {len(cfg['label_files'])} label table(s)", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, running on CPU (slow)", file=sys.stderr)
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    models = {}
    if "ecgfounder" in cfg["models"]:
        models["ecgfounder"] = ecg_embed.load_ecgfounder(
            cfg["models"]["ecgfounder"], PRETRAINED, device
        )
    if "hubert" in cfg["models"]:
        models["hubert"] = ecg_embed.load_hubert(cfg["models"]["hubert"], PRETRAINED, device)

    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", cfg["num_workers"]))
    loader = DataLoader(
        ECGDataset(ecgs.ecg_path.tolist(), cfg),
        batch_size=cfg["batch_size"],
        num_workers=workers,
        shuffle=False,
    )
    parts = {k: [] for k in ["read_ok", "n_nan_leads", "ecgf_emb", "ecgf_dx", "hub_emb"]}
    for i, batch in enumerate(loader):
        parts["read_ok"].append(batch["read_ok"].numpy())
        parts["n_nan_leads"].append(batch["n_nan_leads"].numpy())
        if "ecgfounder" in models:
            emb, dx = ecg_embed.embed_ecgfounder(
                models["ecgfounder"], batch["ecgfounder"].to(device)
            )
            parts["ecgf_emb"].append(emb)
            parts["ecgf_dx"].append(dx)
        if "hubert" in models:
            parts["hub_emb"].append(
                ecg_embed.embed_hubert(models["hubert"], batch["hubert"].to(device))
            )
        if i % cfg["log_every_batches"] == 0:
            print(f"batch {i + 1}/{len(loader)}", flush=True)

    read_ok = np.concatenate(parts["read_ok"])
    blocks = [
        pd.DataFrame(
            {
                "study_id": ecgs.ecg_study_id,
                "subject_id": ecgs.subject_id,
                "read_ok": read_ok.astype(int),
                "n_nan_leads": np.concatenate(parts["n_nan_leads"]),
            }
        )
    ]
    names = {
        "ecgf_emb": lambda n: [f"ecgf_emb_{j:04d}" for j in range(n)],
        "ecgf_dx": lambda n: ecg_embed.ecgfounder_label_columns(),
        "hub_emb": lambda n: [f"hub_emb_{j:03d}" for j in range(n)],
    }
    for key, make_names in names.items():
        if parts[key]:
            arr = np.concatenate(parts[key]).astype(np.float32)
            arr[~read_ok.astype(bool)] = np.nan  # unreadable ECG: missing, not zeros
            blocks.append(pd.DataFrame(arr, columns=make_names(arr.shape[1])))
    table = pd.concat(blocks, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    summary = pd.DataFrame(
        {
            "n_ecgs": [len(table)],
            "n_unreadable": [int((table.read_ok == 0).sum())],
            "n_with_nan_leads": [int((table.n_nan_leads > 0).sum())],
            **{
                f"dim_{k}": [np.concatenate(v).shape[1]]
                for k, v in parts.items()
                if k[-3:] in ("emb", "_dx") and v
            },
        }
    )
    summary.to_csv(run_dir / "embedding_summary.csv", index=False)
    print(f"\nEmbeddings: {out}  ({table.shape[0]} ECGs, {table.shape[1]} columns)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
