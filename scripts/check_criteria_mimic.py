"""Count patients at each step of the HFpEF cohort definition in MIMIC-IV (patient funnel).

Rules: configs/cohort.yaml, implemented in src/multimodal_hfpef/mimic.py.
Repeats the window-dependent steps for every combination in `sensitivity:` of the config.

Reads the data where it is and writes ONLY small count tables into the run folder:
    funnel_mimic_base.csv        steps that do not depend on the time windows
    funnel_mimic_by_window.csv   window-dependent steps for every window combination
    summary_mimic_by_window.csv  patients per group and window combination
No patient-level files are written.

Run:  uv run python scripts/check_criteria_mimic.py --config configs/cohort.yaml
"""

import argparse

import pandas as pd

from multimodal_hfpef.mimic import GROUPS, build_cohort, load_all
from multimodal_hfpef.run import start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cohort.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    win, sens = cfg["time_windows_days"], cfg.get("sensitivity", {})
    windows = [
        (ecg_days, nt_days)
        for ecg_days in sens.get("ecg_to_echo_days", [win["ecg_to_echo"]])
        for nt_days in sens.get("echo_to_ntprobnp_days", [win["echo_to_ntprobnp"]])
    ]

    base, detail, _ = build_cohort(cfg, load_all(cfg), windows)
    summary = (
        detail[detail.step == "FINAL"]
        .pivot_table(
            index=["ecg_window_days", "ntprobnp_window_days"], columns="group", values="patients"
        )
        .reindex(columns=GROUPS)
    )
    base.to_csv(run_dir / "funnel_mimic_base.csv", index=False)
    detail.to_csv(run_dir / "funnel_mimic_by_window.csv", index=False)
    summary.to_csv(run_dir / "summary_mimic_by_window.csv")
    pd.set_option("display.width", 200)
    print(base.to_string(index=False), "\n")
    print(summary.to_string(), "\n")
    print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
