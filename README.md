# multimodal_hfpef

Detecting **heart failure with preserved ejection fraction (HFpEF)** from the routine **12-lead ECG**
combined with **structured clinical data** (diagnoses, labs, medication, vital signs).

HFpEF is about half of all heart failure and is often missed: its diagnosis needs an echocardiogram
and natriuretic peptides (NT-proBNP). This project asks whether a routine ECG, alone or together with
routine clinical data, can flag patients who should get that work-up.

## Research questions

* **Task A:** HFpEF vs. no heart failure
* **Task B:** HFpEF vs. HFrEF (heart failure with reduced ejection fraction)

Labels are verified with the echocardiogram and NT-proBNP (ESC-based criteria), not with diagnosis
codes alone:

| Group | Definition |
|---|---|
| HFpEF (cases) | LVEF >= 50 %, heart-failure diagnosis, NT-proBNP above threshold (125 pg/ml sinus rhythm, 365 pg/ml atrial fibrillation) |
| No HF (control 1, task A) | never a heart-failure diagnosis, LVEF >= 50 %, NT-proBNP below threshold |
| HFrEF (control 2, task B) | heart-failure diagnosis, LVEF < 50 %, NT-proBNP above threshold |

All groups: adults, no valve disease grade II or higher, ECG / echo / NT-proBNP within 7 days.
Every threshold lives in [`configs/cohort.yaml`](configs/cohort.yaml). Variables that define the label
(LVEF, NT-proBNP/BNP, NYHA class) are never model inputs.

## Approach

1. **Baselines:** clinical data only, ECG machine measurements only, and the H2FPEF clinical score
   (logistic regression and LightGBM).
2. **ECG foundation models**, applied to the raw 10-s 12-lead signal:
   [ECGFounder](https://huggingface.co/PKUDigitalHealth/ECGFounder) (MIT licence) and
   [HuBERT-ECG](https://huggingface.co/Edoardo-Coppola/hubert-ecg-base) (CC BY-NC 4.0), first frozen
   (embedding + logistic regression), then ECGFounder fine-tuned per task.
3. **Late fusion:** the fine-tuned ECG output combined with the clinical data. 5-fold cross-fitting
   gives every training patient an ECG prediction from a model that never saw them.
4. **Checks:** label-definition variants, shortcut checks (care setting at the ECG, which labs were
   measured), hyperparameter tuning as a sensitivity analysis.

Evaluation: AUROC with bootstrap 95 % CIs and paired bootstrap comparisons on the same patients.
Splits are at patient level (70 / 15 / 15); the test set is used once, with all models fixed beforehand.

## Data

No data are included in this repository. The development cohort is **MIMIC-IV**, which requires
credentialed access on [PhysioNet](https://physionet.org/):

* [MIMIC-IV](https://physionet.org/content/mimiciv/) v2.2 (hosp, icu), MIMIC-IV-ED, MIMIC-IV-Note
* [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/) (diagnostic ECG matched subset, WFDB format)
* [MIMIC-IV-ECHO](https://physionet.org/content/mimic-iv-echo/) v1.0.1: only the small tables
  (`structured_measurement.csv`, `echo-study-list.csv`, `echo-record-list.csv`); no echo images

Local Heidelberg cohorts are used for external validation and are not publicly available.
All data paths are set in one place, [`src/multimodal_hfpef/paths.py`](src/multimodal_hfpef/paths.py):
adapt them to your system.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.12 (installed by `uv`).

```bash
uv sync                      # creates .venv and installs all packages from uv.lock
uv run pre-commit install    # turns on the git safety checks
mkdir -p logs                # folder for SLURM job logs (not in git)
```

The ECG models need a GPU. Pretrained weights (~750 MB) are downloaded once from Hugging Face into
`~/pretrained_models` (see step 4 below).

## Running the pipeline (MIMIC-IV)

Every script takes `--config configs/<name>.yaml`. Locally: `uv run python <script> --config <config>`.
On a SLURM cluster: `sbatch --job-name=<name> scripts/job.sh <script> <config>`
(GPU steps: add `--partition=gpu --gres=gpu:1`).

| Step | Script | Config |
|---|---|---|
| 1. Patient funnel per criterion (counts only) | `scripts/check_criteria_mimic.py` | `configs/cohort.yaml` |
| 2. Label table + patient-level split | `scripts/make_labels_mimic.py` | `configs/cohort.yaml` |
| 3. Cohort description (Table 1, H2FPEF) | `scripts/describe_cohort_mimic.py` | `configs/cohort.yaml` |
| 4. Clinical + ECG machine features | `scripts/make_features_mimic.py` | `configs/features_mimic.yaml` |
| 5. Baselines | `scripts/train_baseline_mimic.py` | `configs/baseline_mimic.yaml` |
| 6. Frozen ECG embeddings (GPU; first run with `--download-only` for the weights) | `scripts/extract_ecg_embeddings.py` | `configs/ecg_embed_mimic.yaml` |
| 7. Models with frozen embeddings | `scripts/train_baseline_mimic.py` | `configs/baseline_ecg_embed_mimic.yaml` |
| 8. Fine-tune ECGFounder, cross-fitted (GPU) | `scripts/finetune_ecg.py` | `configs/finetune_ecgfounder_mimic.yaml` |
| 9. Late fusion (validation set) | `scripts/train_baseline_mimic.py` | `configs/finetune_fusion_mimic.yaml` |
| 10. Final test set: ECG model outputs (GPU), then evaluation | `scripts/predict_ecg_finetune.py`, `scripts/train_baseline_mimic.py` | `configs/predict_ecgfounder_test_mimic.yaml`, `configs/final_test_mimic.yaml` |

Additional analyses use the same scripts with other configs:

* Label variants: `configs/variants/` (v2: no-HF controls without the NT-proBNP criterion;
  v3: cases without the HF-diagnosis criterion)
* Shortcut checks: `configs/shortcut_mimic.yaml`, `configs/shortcut_ecg_embed_mimic.yaml`,
  `configs/shortcut_ecg_finetune_mimic.yaml`
* Hyperparameter tuning (SLURM job array, 12 settings):
  `sbatch --array=0-11%4 --partition=gpu --gres=gpu:1 scripts/job.sh scripts/finetune_ecg.py configs/tune_ecgfounder_mimic.yaml`;
  tuned model: `configs/finetune_ecgfounder_tuned_mimic.yaml`, `configs/tuned_val_mimic.yaml`, `configs/tuned_test_mimic.yaml`

## Repository layout

```
configs/                one YAML per experiment (all settings and thresholds; no magic numbers in code)
scripts/                entry points (one per pipeline step) + job.sh (SLURM job template)
src/multimodal_hfpef/   reusable code: paths, run tracking, MIMIC cohort logic, ECG models
data/                   NOT in git: raw/ and processed/ (patient-level tables)
outputs/                NOT in git: one folder per run
logs/                   NOT in git: SLURM job logs
```

## Reproducibility

* Each run calls `start_run()` ([`src/multimodal_hfpef/run.py`](src/multimodal_hfpef/run.py)), which creates
  `outputs/<YYYY-MM-DD>/<HHMMSS>_<run_name>[_job<id>]/` with the exact config, the git commit and the package
  versions. Commit code before running; the script warns about uncommitted changes.
* Seeds are set in each config (`seed:`). Configs can inherit from another config with `base:`.
* Generated data files are never overwritten (a new file name is needed for a new version).

## Contributing

* Packages: `uv add <pkg>` / `uv remove <pkg>` (never `pip install`); commit `pyproject.toml` and `uv.lock` together.
* Style: ruff (line length 100). Checks run on every commit; run them manually with
  `uv run pre-commit run --all-files`.
* The pre-commit hooks block any file inside `data/` or `outputs/`, files > 1 MB and private keys.
  Never commit patient data or results.

## Status

Development on MIMIC-IV is complete for the main label definition (including the one-time test-set
evaluation). Next: a joint (end-to-end) ECG + clinical model, fine-tuned models for the label variants,
and external validation on the Heidelberg cardiology data once echocardiography data are available.
