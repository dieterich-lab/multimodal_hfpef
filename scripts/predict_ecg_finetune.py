"""Predict new patients with the saved fine-tuned ECGFounder models (no new training).

Loads the `n_folds` models per task saved by scripts/finetune_ecg.py (run folder `models/`)
and gives every patient of `predict_splits` the average logit of the fold models, exactly as
finetune_ecg.py does for val. Used for the final test-set evaluation: the models stay as they
were chosen on val.

Check: the val patients are predicted again and must match the stored val predictions of the
fine-tuning run (`check_file`); otherwise the script stops before writing anything.

Outputs:
    data/processed/<output_file>   subject_id, task, split, ecgft_logit (never overwritten)
    run folder: summary.csv        per task / split: n, AUROC (averaged fold models)

Run (GPU):
    sbatch --partition=gpu --gres=gpu:1 --job-name=predict_ecgft scripts/job.sh \
        scripts/predict_ecg_finetune.py configs/predict_ecgfounder_test_mimic.yaml
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from multimodal_hfpef import ecg_embed, ecg_finetune
from multimodal_hfpef.paths import MIMIC_ECG, PRETRAINED, PROCESSED, ROOT
from multimodal_hfpef.run import load_config, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/predict_ecgfounder_test_mimic.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    out = PROCESSED / cfg["output_file"]
    if out.exists():
        raise FileExistsError(f"{out} exists. Use a new output_file name.")
    ft = load_config(ROOT / cfg["finetune_config"])  # settings of the fine-tuning run
    m = load_config(ROOT / ft["pretrained_from"])["models"]["ecgfounder"]
    models_dir = ROOT / cfg["models_dir"]
    bs, n_features = ft["train"]["batch_size"], m["architecture"]["filter_list"][-1]
    splits = [*cfg["predict_splits"], cfg["check_split"]]

    labels = pd.read_csv(PROCESSED / ft["labels_file"], dtype={"subject_id": str})
    lab = labels[labels.split.isin(splits)].reset_index(drop=True)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", ft["num_workers"]))
    print(f"reading {len(lab)} ECGs (splits: {', '.join(splits)})", flush=True)
    x, ok = ecg_finetune.load_ecgs([MIMIC_ECG / p for p in lab.ecg_path], m["prep"], workers, bs)
    print(f"ECGs: {tuple(x.shape)}, unreadable: {(~ok).sum()}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, running on CPU (slow)", file=sys.stderr)
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    # Newer GPUs (Ampere / Hopper) use reduced-precision TF32 by default; the models were trained
    # and checked on an older GPU in full float32, so TF32 is switched off to reproduce them
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    pretrained = ecg_embed.load_ecgfounder(m, PRETRAINED, "cpu")

    preds, summary = [], []
    for task in ft["tasks"]:
        d = lab[lab[task].notna() & ok]
        logits = []
        for k in range(ft["n_folds"]):
            model = ecg_finetune.new_classifier(pretrained, n_features, ft["train"]["dropout"])
            state = torch.load(models_dir / f"{task}_fold{k}.pt", map_location="cpu")
            model.load_state_dict(state)
            logits.append(
                ecg_finetune.predict_logits(
                    model.to(device), x[d.index.to_numpy(copy=True)], bs, device
                )
            )
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        p = np.mean(logits, axis=0)  # average of the fold models
        for s in splits:
            sel = (d.split == s).to_numpy()
            preds.append(
                pd.DataFrame(
                    {
                        "subject_id": d.subject_id[sel],
                        "task": task,
                        "split": s,
                        "ecgft_logit": p[sel],
                    }
                )
            )
            auc = roc_auc_score(d[task][sel].astype(int), p[sel])
            summary.append({"task": task, "split": s, "n": int(sel.sum()), "auroc": auc})

    table = pd.concat(preds)
    # Check: val predictions must reproduce the fine-tuning run (same models, same ECGs)
    old = pd.read_csv(PROCESSED / cfg["check_file"], dtype={"subject_id": str})
    new = table[table.split == cfg["check_split"]]
    both = new.merge(old, on=["subject_id", "task", "split"], suffixes=("", "_old"))
    diff = (both.ecgft_logit - both.ecgft_logit_old).abs().max()
    print(f"check on {cfg['check_split']}: {len(both)}/{len(new)} matched, max |diff| {diff:.2e}")
    if len(both) != len(new) or not diff <= cfg["check_tolerance"]:
        raise RuntimeError("predictions do not reproduce the fine-tuning run; nothing written")

    table = table[table.split.isin(cfg["predict_splits"])]
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    summary_df = pd.DataFrame(summary).round(3)
    summary_df.to_csv(run_dir / "summary.csv", index=False)
    print(f"\nPredictions: {out}  ({len(table)} rows)")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
