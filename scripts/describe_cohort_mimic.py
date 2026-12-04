"""Describe the MIMIC-IV HFpEF cohort (Table 1) and calculate the H2FPEF score per group.

Uses the primary time windows (`time_windows_days` in configs/cohort.yaml) and one echo per
patient: the first qualifying echo (index echo). Reality check: the diastolic echo values
(E/e', TR velocity, LA volume) are NOT used in the labels, so clearly worse values in cases
than in control1 support the labels.

H2FPEF (Reddy 2018) from MIMIC data; inputs and assumptions in `h2fpef_inputs:` of the config.
Only patients with all six components get a score (missing components are not set to 0).

Writes ONLY one small aggregate table into the run folder:
    table1_mimic.csv   rows = variables, columns = groups (median [IQR] or n (%))
No patient-level files are written.

Run:  uv run python scripts/describe_cohort_mimic.py --config configs/cohort.yaml
"""

import argparse

import pandas as pd

from multimodal_hfpef.mimic import (
    GROUPS,
    age_at,
    build_cohort,
    closest,
    coded_at_echo,
    first_coded,
    load_all,
)
from multimodal_hfpef.paths import MIMIC_HOSP
from multimodal_hfpef.run import start_run


def load_omr_bmi(subjects: set[str]) -> pd.DataFrame:
    """Outpatient BMI measurements (MIMIC-IV hosp omr table) for these patients."""
    df = pd.read_csv(
        MIMIC_HOSP / "omr.csv.gz",
        usecols=["subject_id", "chartdate", "result_name", "result_value"],
        dtype=str,
    )
    df = df[df.result_name.str.startswith("BMI") & df.subject_id.isin(subjects)]
    df = df.assign(
        omr_time=pd.to_datetime(df.chartdate),
        bmi=pd.to_numeric(df.result_value, errors="coerce"),
    )
    return df.loc[df.bmi.between(10, 80), ["subject_id", "omr_time", "bmi"]]


def load_prescriptions(subjects: set[str], drug_lists: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (all prescription start times, antihypertensive prescriptions with drug name)."""
    pattern = "|".join(sorted({n for names in drug_lists.values() for n in names}))
    any_rx, ah = [], []
    for ch in pd.read_csv(
        MIMIC_HOSP / "prescriptions.csv.gz",
        usecols=["subject_id", "starttime", "drug"],
        dtype=str,
        chunksize=2_000_000,
    ):
        ch = ch[ch.subject_id.isin(subjects)]
        any_rx.append(ch[["subject_id", "starttime"]])
        found = ch.drug.fillna("").str.lower().str.findall(pattern)
        hits = ch.assign(found=found)[found.str.len() > 0]
        ah.append(hits.explode("found")[["subject_id", "starttime", "found"]])
    any_rx, ah = pd.concat(any_rx), pd.concat(ah)
    for d in (any_rx, ah):
        d["rx_time"] = pd.to_datetime(d.pop("starttime"))
    return any_rx, ah


def count_antihypertensives(idx, any_rx, ah, window_days) -> pd.Series:
    """Distinct antihypertensive drugs started within +-window_days of the echo.

    Missing (NaN) if the patient has no prescription at all in that window (no medication data,
    e.g. outpatient echo), so that "no data" is not counted as "no antihypertensives".
    """
    w = pd.Timedelta(days=window_days)

    def within(rx):
        m = idx[["echo_id", "subject_id", "echo_time"]].merge(rx, on="subject_id")
        return m[(m.rx_time - m.echo_time).abs() <= w]

    has_rx = set(within(any_rx).echo_id)
    n = within(ah).groupby("echo_id").found.nunique()
    return idx.echo_id.map(n).fillna(0).where(idx.echo_id.isin(has_rx))


def flag(condition: pd.Series, value: pd.Series) -> pd.Series:
    """1.0 / 0.0, or NaN where the underlying value is missing."""
    return condition.astype(float).where(value.notna())


def add_h2fpef(idx: pd.DataFrame, weights: dict) -> None:
    comp = pd.DataFrame(
        {
            "bmi_over_30": flag(idx.bmi > 30, idx.bmi),
            "two_or_more_antihypertensives": flag(
                idx.n_antihypertensives >= 2, idx.n_antihypertensives
            ),
            "atrial_fibrillation": idx.af_at_echo.astype(float),
            "pasp_over_35_mmhg": flag(idx.pasp > 35, idx.pasp),
            "age_over_60": (idx.age > 60).astype(float),
            "e_over_e_prime_over_9": flag(idx.e_over_e_prime > 9, idx.e_over_e_prime),
        }
    )
    idx["h2fpef_complete"] = comp.notna().all(axis=1)
    idx["h2fpef"] = sum(comp[c] * weights[c] for c in weights)  # NaN if any component missing


def table1(idx: pd.DataFrame, hi: dict) -> pd.DataFrame:
    by = {g: idx[idx.group == g] for g in GROUPS}
    rows = {}

    def add(label, fn):
        rows[label] = {g: fn(d) for g, d in by.items()}

    def med(col, digits=1):
        def f(d):
            s = d[col].dropna()
            if s.empty:
                return "-"
            q1, m, q3 = s.quantile([0.25, 0.5, 0.75])
            miss = 100 * (1 - len(s) / len(d))
            txt = f"{m:.{digits}f} [{q1:.{digits}f}-{q3:.{digits}f}]"
            return txt + (f" ({miss:.0f}% missing)" if miss >= 1 else "")

        return f

    def pct(fn):
        def f(d):
            v = fn(d).dropna().astype(bool)
            if v.empty:
                return "-"
            miss = 100 * (1 - len(v) / len(d))
            txt = f"{v.sum()} ({100 * v.mean():.0f}%)"
            return txt + (f" ({miss:.0f}% missing)" if miss >= 1 else "")

        return f

    def col(name):
        return lambda d: d[name]

    def h2_range(lo, hi_):
        return lambda d: d.h2fpef.between(lo, hi_).where(d.h2fpef.notna())

    add("Patients, n", lambda d: str(len(d)))
    add("Age, years", med("age", 0))
    add("Female", pct(col("female")))
    add("BMI, kg/m2", med("bmi"))
    for name in ["hypertension", "diabetes", "obesity", "chronic_kidney_disease"]:
        add(name.replace("_", " ").capitalize(), pct(col(name)))
    add("Coronary artery disease", pct(col("coronary_artery_disease")))
    add("COPD", pct(col("copd")))
    add("Atrial fibrillation (coded at/before echo)", pct(col("af_at_echo")))
    add("Days between ECG and echo", med("ecg_days_apart"))
    add("--- Label variables ---", lambda d: "")
    add("LVEF, %", med("lvef", 0))
    add("NT-proBNP, pg/ml", med("nt", 0))
    add("--- Echo, NOT used for labels (reality check) ---", lambda d: "")
    add("E/e'", med("e_over_e_prime"))
    add("Septal e', cm/s", med("sept_e_cm"))
    add("Lateral e', cm/s", med("lat_e_cm"))
    add("TR velocity, m/s", med("tr_velocity", 2))
    add("PASP (estimated), mmHg", med("pasp", 0))
    add("LA volume index, ml/m2", med("lavi"))
    add("Septal wall thickness, cm", med("septal_thickness", 2))
    add("Systolic BP at echo, mmHg", med("resting_sbp", 0))
    add("Heart rate at echo, bpm", med("resting_hr", 0))
    add("--- H2FPEF score ---", lambda d: "")
    add(
        ">= 2 antihypertensives",
        pct(lambda d: (d.n_antihypertensives >= 2).where(d.n_antihypertensives.notna())),
    )
    add("All 6 components available", pct(col("h2fpef_complete")))
    add("H2FPEF score (0-9)", med("h2fpef", 0))
    lo, high = hi["low_probability_max"], hi["high_probability_min"]
    add(f"Low probability ({0}-{lo})", pct(h2_range(0, lo)))
    add(f"Intermediate ({lo + 1}-{high - 1})", pct(h2_range(lo + 1, high - 1)))
    add(f"High probability (>= {high})", pct(h2_range(high, 9)))
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cohort.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    hi, win = cfg["h2fpef_inputs"], cfg["time_windows_days"]
    key = (win["ecg_to_echo"], win["echo_to_ntprobnp"])

    data = load_all(cfg)
    _, _, finals = build_cohort(cfg, data, [key])
    # One echo per patient: the first qualifying echo (index echo)
    idx = pd.concat(
        [
            finals[key][g].sort_values("echo_time").drop_duplicates("subject_id").assign(group=g)
            for g in GROUPS
        ],
        ignore_index=True,
    )
    pts, dx = data["patients"], data["dx"]
    tol = cfg["hf_diagnosis_max_days_after_echo"]

    idx["age"] = age_at(idx, pts)
    idx["female"] = idx.subject_id.map(pts.gender).eq("F")
    for name, codes in cfg["comorbidity_codes"].items():
        idx[name] = coded_at_echo(idx, first_coded(dx, codes), tol)
    af_first = first_coded(dx, cfg["icd_codes"]["atrial_fibrillation"])
    idx["af_at_echo"] = coded_at_echo(idx, af_first, tol)
    idx["sept_e_cm"] = idx.sept_e_prime * 100
    idx["lat_e_cm"] = idx.lat_e_prime * 100

    subjects = set(idx.subject_id)
    omr = closest(idx, load_omr_bmi(subjects), "omr_time", hi["bmi_window_days"])
    idx["bmi"] = idx.bmi_echo.fillna(idx.echo_id.map(omr.set_index("echo_id").bmi))
    gradient = idx.tr_mmhg.fillna(4 * idx.tr_velocity**2)
    idx["pasp"] = (gradient + hi["rap_mmhg"]).where(gradient.between(0, 150))
    any_rx, ah = load_prescriptions(subjects, hi["antihypertensives"])
    idx["n_antihypertensives"] = count_antihypertensives(
        idx, any_rx, ah, hi["medication_window_days"]
    )
    add_h2fpef(idx, cfg["h2fpef_score"])

    t1 = table1(idx, hi)
    t1.to_csv(run_dir / "table1_mimic.csv")
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(t1.to_string())


if __name__ == "__main__":
    main()
