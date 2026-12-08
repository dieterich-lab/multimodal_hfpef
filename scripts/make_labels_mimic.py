"""Create the MIMIC-IV label table: one row per patient with group, task labels, ECG and split.

Rules: configs/cohort.yaml (primary `time_windows_days`), implemented in
src/multimodal_hfpef/mimic.py. One row per patient = the first qualifying echo (index echo)
with its closest ECG. Splits are at patient level, stratified by group, seeded from the config.

With `labels.reuse_splits_from`, patients already in that earlier label table keep their split
(so label variants can be compared on mostly the same patients); new patients are split randomly.

Columns:
    subject_id, group (case / control1 / control2), split (train / val / test)
    task_a   1 = HFpEF case, 0 = control1 (no HF), empty for control2
    task_b   1 = HFpEF case, 0 = control2 (HFrEF), empty for control1
    echo_id, echo_time, ecg_study_id, ecg_time, ecg_path (WFDB record, relative to MIMIC_ECG),
    ecg_days_apart, af_ever (AF ever coded: for sinus-rhythm / AF subgroup results)
    label_lvef, label_ntprobnp, ntprobnp_time   -> label variables: NEVER use as model inputs

Output (patient-level, small; never overwritten):
    data/processed/<labels.output_file>        the label table
    outputs/<date>/<time>_cohort[_job<id>]/label_summary.csv   counts per group and split

Run:  sbatch --job-name=labels scripts/job.sh scripts/make_labels_mimic.py configs/cohort.yaml
"""

import argparse

import numpy as np
import pandas as pd

from multimodal_hfpef.mimic import GROUPS, build_cohort, load_all
from multimodal_hfpef.paths import PROCESSED
from multimodal_hfpef.run import start_run


def assign_splits(df: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Random patient-level split within each group (df has one row per patient)."""
    if not np.isclose(sum(fractions.values()), 1):
        raise ValueError(f"split_fractions must sum to 1, got {fractions}")
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    for g in GROUPS:
        rows = rng.permutation(df.index[df.group == g].to_numpy(copy=True))  # writable copy
        cuts = np.round(np.cumsum(list(fractions.values())) * len(rows)).astype(int)
        start = 0
        for name, end in zip(fractions, cuts, strict=True):
            split.loc[rows[start:end]] = name
            start = end
    return split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cohort.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    out = PROCESSED / cfg["labels"]["output_file"]
    if out.exists():
        raise FileExistsError(f"{out} exists. Use a new output_file name (e.g. labels_v2.csv).")
    win = cfg["time_windows_days"]
    key = (win["ecg_to_echo"], win["echo_to_ntprobnp"])

    _, _, finals = build_cohort(cfg, load_all(cfg), [key])
    labels = pd.concat(
        [
            finals[key][g].sort_values("echo_time").drop_duplicates("subject_id").assign(group=g)
            for g in GROUPS
        ],
        ignore_index=True,
    )
    assert labels.subject_id.is_unique, "a patient is in more than one group"
    labels = labels.sort_values("subject_id", key=lambda s: s.astype(int), ignore_index=True)
    fractions = cfg["labels"]["split_fractions"]
    reuse = cfg["labels"].get("reuse_splits_from")
    if reuse:  # keep each patient's split from an earlier label table (comparable variants)
        old = pd.read_csv(
            PROCESSED / reuse, dtype={"subject_id": str}, usecols=["subject_id", "split"]
        )
        labels["split"] = labels.subject_id.map(old.set_index("subject_id").split)
        new = labels.split.isna()
        labels.loc[new, "split"] = assign_splits(labels[new], fractions, cfg["seed"])
    else:
        labels["split"] = assign_splits(labels, fractions, cfg["seed"])
    labels["task_a"] = labels.group.map({"case": 1, "control1": 0}).astype("Int8")
    labels["task_b"] = labels.group.map({"case": 1, "control2": 0}).astype("Int8")
    labels = labels.rename(
        columns={
            "af": "af_ever",
            "lvef": "label_lvef",
            "nt": "label_ntprobnp",
            "nt_time": "ntprobnp_time",
        }
    )
    cols = [
        "subject_id",
        "group",
        "split",
        "task_a",
        "task_b",
        "echo_id",
        "echo_time",
        "ecg_study_id",
        "ecg_time",
        "ecg_path",
        "ecg_days_apart",
        "af_ever",
        "label_lvef",
        "label_ntprobnp",
        "ntprobnp_time",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    labels[cols].to_csv(out, index=False)

    summary = pd.crosstab(labels.group, labels.split, margins=True).reindex(
        columns=[*cfg["labels"]["split_fractions"], "All"]
    )
    af = pd.crosstab(labels.group, labels.split, values=labels.af_ever, aggfunc="sum")
    summary.to_csv(run_dir / "label_summary.csv")
    af.to_csv(run_dir / "label_summary_af.csv")
    print(f"Label table: {out}  ({len(labels)} patients)\n")
    print("Patients per group and split:\n", summary.to_string(), "\n")
    print("Of these with AF ever coded:\n", af.to_string())


if __name__ == "__main__":
    main()
