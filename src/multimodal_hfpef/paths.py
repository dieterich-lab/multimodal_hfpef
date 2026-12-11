"""Single source of truth for project paths. Import these instead of hard-coding paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"  # original data, read-only, never modified
PROCESSED = DATA / "processed"  # final, model-ready data
OUTPUTS = ROOT / "outputs"  # one sub-folder per run (see run.py)
CONFIGS = ROOT / "configs"
# Pretrained model weights (Hugging Face cache, ~750 MB): outside the repo, never in git
PRETRAINED = Path.home() / "pretrained_models"

# --- Source datasets (read-only, read in place; never copy or extract into the repo) ---
# Dataset 1: all Heidelberg cardiology patients, 2019-2026
HD_ECG = Path("/prj/acribis/Study/exports/acribis_ekgs_heidelberg")  # DICOM ECGs inside 3 zips
HD_EHR = Path("/prj/acribis/Study/exports/acribis_ehr_heidelberg/pseukompletteLieferungMit0")
# Dataset 2: MIMIC-IV v2.2 (+ ECG matched subset, ED, notes)
MIMIC = Path("/biodb/mimic-iv")
MIMIC_HOSP = MIMIC / "mimic-iv-2.2" / "hosp"
MIMIC_ICU = MIMIC / "mimic-iv-2.2" / "icu"
MIMIC_ED = MIMIC / "mimic-iv-ed" / "2.2" / "ed"
MIMIC_ECG = MIMIC / "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0"
MIMIC_NOTE = MIMIC / "mimic-iv-note" / "2.2" / "note"
# MIMIC-IV-ECHO v1.0.1: only the small tables (no DICOM images), downloaded by the user
MIMIC_ECHO = Path("/beegfs/homes/shegde/datasets/mimic-iv-echo/1.0.1")
# Dataset 3: ACRIBiS broad-consent cohort (EHR + ECGs + IMI-EDC study CRF with LVEF)
BC = Path("/prj/acribis/Study/exports/all_heidelberg_cardio/broad_consent_acribis")
BC_EDC = BC / "IMI-EDC"
