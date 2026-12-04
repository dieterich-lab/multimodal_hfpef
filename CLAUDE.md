# CLAUDE.md

Context for Claude Code. Keep this short and current; update it when conventions change.

## Project
Multimodal modelling of HFpEF (heart failure with preserved ejection fraction).
Clinical research data, so treat all data as sensitive patient data.
Runs on a SLURM cluster (login node has no GPU; submit heavy jobs with `sbatch scripts/job.sh <script> <config>`).

## Hard rules
- **Never** commit, print in full, copy outside the repo, or send to any external service anything from `data/` or `outputs/`.
  Show only aggregate statistics / shapes / column names when inspecting data.
- **Never** edit, create, copy or delete data files yourself, or generate large files (processed data, models, big outputs), to protect the data and save disk space.
  README / documentation files (incl. `data/README.md`) may be edited.
  Write the code; the user runs it. Ask before running anything that writes large files (data, models, big outputs).
- **Never** create many files at once, and never more than **1000 files in one folder**. This applies to code you write too:
  save per-sample results into one combined file (e.g. CSV/Parquet/HDF5), or split into sub-folders of < 1000 files each.
- When introducing any new tool, package or module, tell the user what it is and give a short explanation of how it works.
- Manage packages only with `uv add <pkg>` / `uv remove <pkg>` (never `pip install`). Commit `pyproject.toml` + `uv.lock` together.
- Run Python via `uv run ...`.
- Don't commit or push unless asked. Don't bypass hooks (`--no-verify`).
- No AI attribution in commits or PRs (no `Co-Authored-By: Claude`, no "Generated with Claude Code").

## Conventions
- Reusable code in `src/multimodal_hfpef/`; entry points in `scripts/`.
- Paths: import from `multimodal_hfpef.paths`, never hard-code absolute paths.
- Every experiment: a YAML in `configs/` + `start_run()` from `multimodal_hfpef.run`
  (creates `outputs/<YYYY-MM-DD>/<HHMMSS>_<name>[_job<id>]/` with config + git commit; SLURM logs in `logs/<YYYY-MM-DD>/<job-name>_<id>.out`). No magic numbers in code; put them in the config.
- Set seeds via the config (`seed:`).
- New data files get a row in the inventory in `data/README.md` (Claude may update it).
- Style: ruff (line length 100). Check with `uv run pre-commit run --all-files`.

## Commands (user prefers plain `uv` commands; no Makefile)
- Setup: `uv sync && uv run pre-commit install && mkdir -p logs`
- Add package: `uv add <pkg>`
- Run: `uv run python scripts/<script>.py --config configs/<x>.yaml`
- Cluster: `sbatch scripts/job.sh scripts/<script>.py configs/<x>.yaml`
- Checks: `uv run pre-commit run --all-files`

## Study plan (from clinical meeting, 2026-11)
- Goal: detect HFpEF from 12-lead ECG + structured clinical data (imaging/echo images later, not now).
- Secondary (if labels allow): decompensated HFpEF at admission (likely MIMIC, ED/ICU).
- Labels must be verified with echo LVEF (≥ ~50%) + natriuretic peptides (NT-proBNP/BNP); ICD codes alone = noisy labels.
- Datasets: local cardiology 2019–2026 (preferred development set, contents not yet verified), MIMIC-IV ECG,
  EDB (~10k+), local broad-consent cohort; external tests: Emory, Hvidovre, HK (~995, small).
- Known risks: lab missingness, structured data heterogeneous across sites (ECG generalises better).
- Baselines: structured-data-only model, ECG-only model, clinical HFpEF risk scores (H2FPEF, HFA-PEFF; echo inputs may be missing).
- Splits must be at patient level (no patient in more than one split).

## Current status
- 2026-11-24: setup done; starting work with the real data, scripts and runs.
- 2026-11-26: stage = cohort definition. Clinician's criteria received and encoded in `configs/cohort.yaml`
  (open questions marked `TODO(clinician)`, to settle at next week's meeting).
  Next: characterise local cardiology dataset (LVEF, NT-proBNP, NYHA, valve grade, E/e', PASP, meds, AF; timing).
- 2026-12-04: cohort definition agreed with clinician (in `configs/cohort.yaml`): cases = HFpEF;
  task A vs control1 (no HF ever, LVEF >= 50, NT-proBNP below threshold); task B vs control2
  (HFrEF: HF dx, LVEF < 50, NT-proBNP above threshold). LVEF >= 50; HF dx code replaces NYHA if missing;
  whole study: adults, no valve disease >= grade II. Time windows 7 d (our default).
  D1 echo parameters requested via amendment of Data Request 176. Next: MIMIC label table + baselines.
- 2026-11-26 data check (aggregate counts, see paths in `src/multimodal_hfpef/paths.py`):
  - D1 Heidelberg cardiology: ~93k patients, 293k DICOM ECGs (in zips, ~97k files/zip folder: never extract flat),
    NT-proBNP in ~49k patients, ICD-10-GM I50.1x encodes NYHA I-IV. **No LVEF/echo in export** -> must be requested.
  - D2 MIMIC-IV: 161k ECG patients, NT-proBNP ~29k, I50.3x/428.3x (diastolic HF) ~12k; LVEF only from discharge-note text (~42k pts).
  - D3 Broad consent: ~3.6k patients, 23k ECGs, NT-proBNP ~2.6k; IMI-EDC CRF (~640 pts) has LVEF, HF type, dyspnoea (NYHA-like), valve, AF, height/weight.
  - MIMIC-IV-ECHO v1.0.1 (not downloaded): use only its small tables (`structured_measurement.csv`, `echo-study-list.csv`,
    `echo-record-list.csv`; 206k studies / 91k patients, incl. LVEF) for labels. DICOM images (~1.7 TB) not needed now.
    Downloaded to `paths.MIMIC_ECHO`. TTE has LVEF, E/e', TR velocity, valve grades, height/weight (no PASP/RAP).
    `scripts/check_criteria_mimic.py` funnel (2026-11-26): ~5.6k case / ~1.0k control candidates; NT-proBNP availability is the bottleneck.
    Window sensitivity (closest ECG / NT-proBNP): strictest 7d/7d still gives 4.8k cases / 0.8k controls (median ECG-echo gap ~1 day),
    so short windows cost little -> suggested to clinician.
  - UK Biobank (`/biodb/ukbiobank/ukb676296.csv`, app 58030; full ECG XMLs stored elsewhere by user): 29.7k with
    ECG + CMR LVEF >= 50 (same visit), but no NT-proBNP (Olink only at baseline, relative units), no echo/NYHA,
    only ~96 prevalent HF -> not usable for HFpEF labels; possible use: ECG->LVEF pretraining, incident-HF analysis.
  - ECG file names = `<pid>_<YYYYMMDDhhmmss>_<uid>.dcm`, so pid + ECG time are known without opening files.
- Leakage rule: variables that define the label (LVEF, NT-proBNP/BNP, NYHA) must NOT be model inputs;
  a score used to define the label (e.g. H2FPEF) cannot also be a baseline.
