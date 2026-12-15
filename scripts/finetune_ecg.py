"""Fine-tune ECGFounder per task (ECG only), with cross-fitting for late fusion.

For each task (A: HFpEF vs no HF, B: HFpEF vs HFrEF):
  - The train split is cut into `n_folds` parts. For each part, a fresh copy of the pretrained
    ECGFounder is fine-tuned on the other parts (src/multimodal_hfpef/ecg_finetune.py) and
    predicts the left-out part. So every training patient gets a prediction from a model that
    never saw them ("cross-fitting"): needed to train a fusion model with clinical data later
    without over-confident ECG predictions.
  - Patients of `predict_splits` (val during development; test only once at the end) get the
    average prediction of the `n_folds` models.
Evaluation with CIs and paired comparisons (vs frozen ECGFounder, clinical data, late fusion) is
done by scripts/train_baseline_mimic.py with configs/finetune_fusion_mimic.yaml.

Hyperparameter tuning (configs/tune_ecgfounder_mimic.yaml): `grid:` lists values per setting
(e.g. train.lr_backbone); a SLURM job array runs one combination per array task
(SLURM_ARRAY_TASK_ID = index into all combinations). Settings are compared by the cross-fitted
AUROC on train, so val and test are not used for the choice. `train_by_task:` sets different
training settings per task (e.g. the best setting of each task).

Outputs:
    data/processed/<output_file>   subject_id, task, split, ecgft_logit (never overwritten)
    run folder:
        training_log.csv           per task / fold / epoch: train loss, AUROC on the stop set
        fold_summary.csv           per task / fold: best epoch, AUROC left-out part, AUROC val
        summary.csv                per task: AUROC cross-fitted train, AUROC val (averaged model)
                                   (+ the settings of this trial with `grid:`)
        trial.yaml                 (with `grid:`) settings of this grid combination
        models/<task>_fold<k>.pt   fine-tuned weights (with `save_models: true`; ~120 MB each)

Run (GPU):
    sbatch --partition=gpu --gres=gpu:1 --job-name=finetune_ecg scripts/job.sh \
        scripts/finetune_ecg.py configs/finetune_ecgfounder_mimic.yaml
"""

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from multimodal_hfpef import ecg_embed, ecg_finetune
from multimodal_hfpef.paths import MIMIC_ECG, PRETRAINED, PROCESSED, ROOT
from multimodal_hfpef.run import load_config, set_seed, start_run


def apply_grid_trial(cfg: dict, run_dir) -> dict:
    """With `grid: {section.name: [values]}`: set the combination SLURM_ARRAY_TASK_ID in cfg."""
    grid = cfg.get("grid")
    if not grid:
        return {}
    combos = list(itertools.product(*grid.values()))
    trial = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if trial >= len(combos):
        raise ValueError(f"array task {trial}, but the grid has only {len(combos)} combinations")
    params = dict(zip(grid, combos[trial], strict=True))
    for key, value in params.items():
        section, name = key.split(".")
        if name not in cfg[section]:
            raise KeyError(f"grid key {key}: no setting {name} in {section}")
        cfg[section][name] = value
    with open(run_dir / "trial.yaml", "w") as f:
        yaml.safe_dump({"trial": trial, "n_trials": len(combos), **params}, f)
    print(f"grid trial {trial} of {len(combos)}: {params}", flush=True)
    return params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/finetune_ecgfounder_mimic.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    params = apply_grid_trial(cfg, run_dir)
    out = PROCESSED / cfg["output_file"] if cfg["output_file"] else None  # null: tuning only
    if out is not None and out.exists():
        raise FileExistsError(f"{out} exists. Use a new output_file name.")
    m = load_config(ROOT / cfg["pretrained_from"])["models"]["ecgfounder"]
    prep, fs, seed = m["prep"], m["prep"]["fs"], cfg["seed"]
    bs = cfg["train"]["batch_size"]
    n_features = m["architecture"]["filter_list"][-1]

    labels = pd.read_csv(PROCESSED / cfg["labels_file"], dtype={"subject_id": str})
    lab = labels[labels.split.isin(["train", *cfg["predict_splits"]])].reset_index(drop=True)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", cfg["num_workers"]))
    splits = ", ".join(["train", *cfg["predict_splits"]])
    print(f"reading {len(lab)} ECGs (splits: {splits})", flush=True)
    x, ok = ecg_finetune.load_ecgs([MIMIC_ECG / p for p in lab.ecg_path], prep, workers, bs)
    print(f"ECGs: {tuple(x.shape)}, unreadable: {(~ok).sum()}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, running on CPU (very slow)", file=sys.stderr)
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    # Same precision on every GPU type (newer GPUs would otherwise use reduced-precision TF32)
    torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = cfg["allow_tf32"]
    pretrained = ecg_embed.load_ecgfounder(m, PRETRAINED, "cpu")
    if cfg["save_models"]:
        (run_dir / "models").mkdir()

    preds, log_rows, fold_rows, summary = [], [], [], []
    for task in cfg["tasks"]:
        tr_cfg = {**cfg["train"], **(cfg.get("train_by_task") or {}).get(task, {})}
        d = lab[lab[task].notna() & ok]
        tr = d[d.split == "train"]
        y_tr = tr[task].astype(int).to_numpy()
        x_tr = x[tr.index.to_numpy(copy=True)]
        evs = {s: d[d.split == s] for s in cfg["predict_splits"]}
        oof = np.full(len(tr), np.nan)
        ev_logits = {s: [] for s in evs}
        folds = StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=seed)
        for k, (fit_i, left_i) in enumerate(folds.split(tr, y_tr)):
            set_seed(seed + k)
            fit_i, stop_i = train_test_split(
                fit_i,
                test_size=cfg["early_stopping_fraction"],
                stratify=y_tr[fit_i],
                random_state=seed + k,
            )
            model = ecg_finetune.new_classifier(pretrained, n_features, tr_cfg["dropout"])
            model = model.to(device)

            def log(epoch, loss, auc, task=task, k=k):
                log_rows.append(
                    {"task": task, "fold": k, "epoch": epoch, "train_loss": loss, "stop_auroc": auc}
                )
                print(f"{task} fold {k} epoch {epoch}: loss {loss:.4f}  stop AUROC {auc:.3f}")
                sys.stdout.flush()

            best_epoch, best_auc = ecg_finetune.train_model(
                model,
                x_tr[fit_i],
                y_tr[fit_i],
                x_tr[stop_i],
                y_tr[stop_i],
                tr_cfg,
                cfg["augment"],
                fs,
                device,
                log,
            )
            oof[left_i] = ecg_finetune.predict_logits(model, x_tr[left_i], bs, device)
            row = {
                "task": task,
                "fold": k,
                "best_epoch": best_epoch,
                "stop_auroc": best_auc,
                "left_out_auroc": roc_auc_score(y_tr[left_i], oof[left_i]),
            }
            for s, ev in evs.items():
                p = ecg_finetune.predict_logits(model, x[ev.index.to_numpy(copy=True)], bs, device)
                ev_logits[s].append(p)
                row[f"{s}_auroc"] = roc_auc_score(ev[task].astype(int), p)
            fold_rows.append(row)
            print(f"{task} fold {k} done: {row}", flush=True)
            if cfg["save_models"]:
                torch.save(model.state_dict(), run_dir / "models" / f"{task}_fold{k}.pt")
            del model
            torch.cuda.empty_cache()

        preds.append(
            pd.DataFrame(
                {"subject_id": tr.subject_id, "task": task, "split": "train", "ecgft_logit": oof}
            )
        )
        s_row = {"task": task, **params, "train_crossfitted_auroc": roc_auc_score(y_tr, oof)}
        for s, ev in evs.items():
            p = np.mean(ev_logits[s], axis=0)  # average of the fold models
            preds.append(
                pd.DataFrame(
                    {"subject_id": ev.subject_id, "task": task, "split": s, "ecgft_logit": p}
                )
            )
            s_row[f"{s}_auroc"] = roc_auc_score(ev[task].astype(int), p)
        summary.append(s_row)

    table = pd.concat(preds)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
    pd.DataFrame(log_rows).round(4).to_csv(run_dir / "training_log.csv", index=False)
    folds_df = pd.DataFrame(fold_rows).round(3)
    folds_df.to_csv(run_dir / "fold_summary.csv", index=False)
    summary_df = pd.DataFrame(summary).round(3)
    summary_df.to_csv(run_dir / "summary.csv", index=False)
    if out is not None:
        print(f"\nPredictions: {out}  ({len(table)} rows)")
    print(folds_df.to_string(index=False))
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
