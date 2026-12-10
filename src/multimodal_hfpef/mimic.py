"""MIMIC-IV loaders and the HFpEF cohort definition (rules in configs/cohort.yaml).

Data are read where they are (paths from multimodal_hfpef.paths); nothing is written here.

Groups (one label per patient):
    case      HFpEF: LVEF >= 50, no previous LVEF < 50, HF diagnosis, NT-proBNP above threshold
    control1  no HF: LVEF >= 50, no previous LVEF < 50, never an HF diagnosis, NT-proBNP below
    control2  HFrEF: LVEF < 50, HF diagnosis, NT-proBNP above threshold, not also a case
Whole study: adults only, no valve disease >= grade II / prosthetic valve.
NT-proBNP threshold: 125 (sinus rhythm) / 365 (AF ever coded).
"""

import csv
import gzip

import pandas as pd

from multimodal_hfpef.paths import MIMIC_ECG, MIMIC_ECHO, MIMIC_ED, MIMIC_HOSP, MIMIC_ICU

NTPROBNP_ITEMID = "50963"  # MIMIC-IV hosp lab item "NTproBNP"
GROUPS = ["case", "control1", "control2"]
CARE_SETTINGS = ["icu", "ed", "inpatient", "outpatient"]  # priority order (see care_setting)
VALVE_COLS = [
    "mitral_regurg",
    "aortic_regurg",
    "tricuspid_regurg",
    "pulm_regurg",
    "mitral_stenosis",
    "aortic_stenosis",
    "pulm_stenosis",
]
# Echo fields that are only filled when a prosthetic valve, ring or clip is present
PROSTHESIS_COLS = ["avr_structure1", "mvr_structure1", "tvr_structure1"]
# Numeric echo measurements kept (names as in MIMIC-IV-ECHO structured-measurement)
ECHO_NUMERIC = [
    "lvef",
    "biplane_lvef",
    "mean_E_to_eprime",
    "e_e_prime",
    "mv_peak_e",
    "sept_e_prime",
    "lat_e_prime",
    "tr_velocity",
    "tr_mmhg",
    "la_vol",
    "body_surface_area",
    "height_cm",
    "weight_kg",
    "height_inches",
    "weight_pounds",
    "septal_thickness",
    "inf_lat_thickness",
    "resting_sbp",
    "resting_hr",
]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_echo(grade2_prefixes: list[str]) -> pd.DataFrame:
    """One row per transthoracic echo (TTE) study, numeric measurements + derived values."""
    keep = {*ECHO_NUMERIC, *VALVE_COLS, *PROSTHESIS_COLS}
    rows = []
    with gzip.open(MIMIC_ECHO / "structured-measurement.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["test_type"] == "tte" and r["measurement"] in keep and r["result"].strip():
                rows.append(
                    (
                        r["subject_id"],
                        r["measurement_id"],
                        r["measurement_datetime"],
                        r["measurement"],
                        r["result"].strip().lower(),
                    )
                )
    long = pd.DataFrame(
        rows, columns=["subject_id", "echo_id", "echo_time", "measurement", "result"]
    )
    echo = long.pivot_table(
        index=["subject_id", "echo_id", "echo_time"],
        columns="measurement",
        values="result",
        aggfunc="first",
    ).reset_index()
    echo = echo.reindex(columns=[*echo.columns, *(keep - set(echo.columns))])
    echo["echo_time"] = pd.to_datetime(echo["echo_time"])
    for c in ECHO_NUMERIC:
        echo[c] = pd.to_numeric(echo[c], errors="coerce")

    ef = echo["lvef"].fillna(echo["biplane_lvef"])
    echo["lvef"] = ef.where(ef.between(5, 90))
    # E/e': reported ratio, otherwise E / mean(septal e', lateral e')
    e_prime = echo[["sept_e_prime", "lat_e_prime"]].mean(axis=1)
    ee = echo["mean_E_to_eprime"].fillna(echo["e_e_prime"]).fillna(echo["mv_peak_e"] / e_prime)
    echo["e_over_e_prime"] = ee.where(ee.between(2, 50))
    echo["has_ee"] = echo["e_over_e_prime"].notna()
    echo["has_tr"] = echo["tr_velocity"].notna()
    # Height / weight in cm / kg (fall back to inches / pounds), BMI, LA volume index
    h = echo["height_cm"].fillna(echo["height_inches"] * 2.54)
    w = echo["weight_kg"].fillna(echo["weight_pounds"] * 0.4536)
    h, w = h.where(h.between(120, 220)), w.where(w.between(30, 300))
    echo["bmi_echo"] = w / (h / 100) ** 2
    lavi = echo["la_vol"] / echo["body_surface_area"]
    echo["lavi"] = lavi.where(lavi.between(5, 150))
    # Valve disease >= grade II and prosthetic valves
    echo["valve_grade2"] = False
    for c in VALVE_COLS:
        echo["valve_grade2"] |= echo[c].fillna("").str.startswith(tuple(grade2_prefixes))
    echo["prosthesis"] = echo[PROSTHESIS_COLS].notna().any(axis=1)
    return echo.drop(columns=VALVE_COLS + PROSTHESIS_COLS)


def load_ecg_times() -> pd.DataFrame:
    """One row per ECG: patient, ECG study id, time and WFDB record path (relative to MIMIC_ECG)."""
    df = pd.read_csv(
        MIMIC_ECG / "record_list.csv",
        usecols=["subject_id", "study_id", "ecg_time", "path"],
        dtype=str,
    )
    df["ecg_time"] = pd.to_datetime(df["ecg_time"])
    return df


def load_ntprobnp() -> pd.DataFrame:
    rows = []
    with gzip.open(MIMIC_HOSP / "labevents.csv.gz", "rt") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_s, i_item, i_t, i_v = (
            h.index(c) for c in ("subject_id", "itemid", "charttime", "valuenum")
        )
        for row in rd:
            if row[i_item] == NTPROBNP_ITEMID and row[i_v]:
                rows.append((row[i_s], row[i_t], float(row[i_v])))
    df = pd.DataFrame(rows, columns=["subject_id", "lab_time", "ntprobnp"])
    df["lab_time"] = pd.to_datetime(df["lab_time"])
    return df


def load_patients() -> pd.DataFrame:
    """Sex and anchor_age / anchor_year per patient (to compute age at the echo)."""
    return pd.read_csv(
        MIMIC_HOSP / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
        dtype={"subject_id": str},
    ).set_index("subject_id")


def load_diagnoses() -> pd.DataFrame:
    """All ICD diagnoses with the admission and discharge time of their hospital stay."""
    dx = pd.read_csv(
        MIMIC_HOSP / "diagnoses_icd.csv.gz",
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
        dtype=str,
    )
    adm = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        usecols=["hadm_id", "admittime", "dischtime"],
        dtype={"hadm_id": str},
        parse_dates=["admittime", "dischtime"],
    )
    return dx.merge(adm, on="hadm_id", how="left")


def care_setting(idx: pd.DataFrame) -> pd.Series:
    """Where each patient was at `index_time` (idx: subject_id, index_time; one row per patient).

    icu (ICU stay) > ed (emergency department stay) > inpatient (hospital stay) > outpatient
    (none of these). Used to check whether models learn the care setting instead of the disease.
    """
    stays = {  # lowest priority first: later settings overwrite earlier ones
        "inpatient": (MIMIC_HOSP / "admissions.csv.gz", "admittime", "dischtime"),
        "ed": (MIMIC_ED / "edstays.csv.gz", "intime", "outtime"),
        "icu": (MIMIC_ICU / "icustays.csv.gz", "intime", "outtime"),
    }
    setting = pd.Series("outpatient", index=idx.subject_id, name="care_setting")
    for name, (path, start, end) in stays.items():
        s = pd.read_csv(
            path,
            usecols=["subject_id", start, end],
            dtype={"subject_id": str},
            parse_dates=[start, end],
        )
        m = idx[["subject_id", "index_time"]].merge(s, on="subject_id")
        inside = set(m.loc[(m.index_time >= m[start]) & (m.index_time <= m[end]), "subject_id"])
        setting[setting.index.isin(inside)] = name
    return setting


def load_all(cfg: dict) -> dict:
    """Everything build_cohort() needs. Takes a few minutes (streams the large lab file)."""
    return {
        "echo": load_echo(cfg["exclusions"]["valve_grade2_prefixes"]),
        "ecg": load_ecg_times(),
        "ntprobnp": load_ntprobnp(),
        "patients": load_patients(),
        "dx": load_diagnoses(),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def match_codes(dx: pd.DataFrame, codes: dict) -> pd.Series:
    """True for diagnoses whose ICD code starts with one of codes['icd10'] / codes['icd9']."""
    m10 = (dx.icd_version == "10") & dx.icd_code.str.startswith(tuple(map(str, codes["icd10"])))
    m9 = (dx.icd_version == "9") & dx.icd_code.str.startswith(tuple(map(str, codes["icd9"])))
    return m10 | m9


def first_coded(dx: pd.DataFrame, codes: dict) -> pd.Series:
    """Admission time of the first hospital stay with one of these codes, per patient."""
    return dx[match_codes(dx, codes)].groupby("subject_id").admittime.min()


def coded_at_echo(echos: pd.DataFrame, first: pd.Series, max_days_after: float) -> pd.Series:
    """True if the code was given in a stay that started before the echo (or <= N days after)."""
    tol = pd.Timedelta(days=max_days_after)
    return echos.subject_id.map(first) <= echos.echo_time + tol


def age_at(echos: pd.DataFrame, pts: pd.DataFrame) -> pd.Series:
    return (
        echos.subject_id.map(pts.anchor_age)
        + echos.echo_time.dt.year
        - echos.subject_id.map(pts.anchor_year)
    )


def closest(left: pd.DataFrame, right: pd.DataFrame, t_right: str, max_days: float) -> pd.DataFrame:
    """For each echo, the closest-in-time row of `right` (same patient) within `max_days`.

    Adds column `days_apart` (absolute difference in days). Echos without a match are dropped.
    """
    m = left[["subject_id", "echo_id", "echo_time"]].merge(right, on="subject_id")
    m["days_apart"] = (m["echo_time"] - m[t_right]).abs().dt.total_seconds() / 86400
    m = m[m["days_apart"] <= max_days]
    return m.sort_values("days_apart").drop_duplicates("echo_id")


# ---------------------------------------------------------------------------
# Cohort definition
# ---------------------------------------------------------------------------
def build_cohort(cfg: dict, data: dict, windows: list[tuple[int, int]]):
    """Apply the cohort rules. `windows` = list of (ecg_days, ntprobnp_days).

    Returns (base_counts, window_counts, finals); finals[(ecg_days, nt_days)][group] is a
    DataFrame of qualifying echos (one or more per patient) with columns from load_echo plus
    nt / nt_time (closest NT-proBNP), af (AF ever coded), ecg_days_apart and the chosen ECG
    (ecg_study_id, ecg_time, ecg_path).
    """
    case, excl = cfg["hfpef_case"], cfg["exclusions"]
    c1, c2, codes = cfg["control1"], cfg["control2"], cfg["icd_codes"]
    echo, pts, dx = data["echo"], data["patients"], data["dx"]
    hf_first = first_coded(dx, codes["heart_failure"])
    af = set(dx.loc[match_codes(dx, codes["atrial_fibrillation"]), "subject_id"])
    prosthesis_icd = set(dx.loc[match_codes(dx, codes["prosthetic_valve"]), "subject_id"])

    base_rows = []

    def log(group, step, df):
        base_rows.append(
            {
                "group": group,
                "step": step,
                "patients": df["subject_id"].nunique(),
                "echos": df["echo_id"].nunique(),
            }
        )

    # --- Steps that do not depend on the time windows ---
    e = echo[echo.lvef.notna()]
    log("all", "1. TTE with LVEF", e)
    # Echo patients missing from MIMIC-IV v2.2 hosp have no labs/diagnoses here: drop them
    e = e[e.subject_id.isin(pts.index)]
    log("all", "2. in MIMIC-IV v2.2 hospital data (age, labs, diagnoses)", e)
    e = e[age_at(e, pts) >= excl["min_age"]]
    log("all", f"3. age >= {excl['min_age']}", e)

    valve_echo = echo.valve_grade2 | (echo.prosthesis & excl["exclude_prosthetic_valves"])
    if excl.get("valve_exclusion", "any_time") == "up_to_echo":
        first_valve = echo[valve_echo].groupby("subject_id").echo_time.min()
        has_valve = e.subject_id.map(first_valve) <= e.echo_time
    else:  # any_time
        has_valve = e.subject_id.isin(set(echo.loc[valve_echo, "subject_id"]))
    if excl["exclude_prosthetic_valves"]:
        has_valve |= e.subject_id.isin(prosthesis_icd)
    e = e[~has_valve]
    log("all", f"4. no valve disease >= grade II / prosthetic valve ({excl['valve_exclusion']})", e)

    first_low = (
        echo[echo.lvef < excl["any_previous_lvef_below"]].groupby("subject_id").echo_time.min()
    )
    no_prev_low = ~(e.subject_id.map(first_low) < e.echo_time)
    hf_at_echo = coded_at_echo(e, hf_first, cfg["hf_diagnosis_max_days_after_echo"])
    hf_ever = e.subject_id.isin(hf_first.index)

    steps = {
        "case": [
            (f"5. LVEF >= {case['lvef_min']}", e.lvef >= case["lvef_min"]),
            (f"6. no previous LVEF < {excl['any_previous_lvef_below']}", no_prev_low),
        ]
        + (
            [("7. HF diagnosis at/before the echo", hf_at_echo)]
            if case.get("require_hf_diagnosis", True)
            else []
        ),
        "control1": [
            (f"5. LVEF >= {c1['lvef_min']}", e.lvef >= c1["lvef_min"]),
            (f"6. no previous LVEF < {excl['any_previous_lvef_below']}", no_prev_low),
            ("7. never an HF diagnosis", ~hf_ever),
        ],
        "control2": [
            (f"5. LVEF < {c2['lvef_below']}", e.lvef < c2["lvef_below"]),
            ("6. HF diagnosis at/before the echo", hf_at_echo),
        ],
    }
    subsets = {}
    for g in GROUPS:
        mask = pd.Series(True, index=e.index)
        for name, m in steps[g]:
            mask &= m
            log(g, name, e[mask])
        subsets[g] = e[mask]

    # --- Closest ECG and closest NT-proBNP per echo, computed once for the widest window ---
    candidates = pd.concat(subsets.values()).drop_duplicates("echo_id")
    ecg_pairs = closest(candidates, data["ecg"], "ecg_time", max(w[0] for w in windows))
    nt_pairs = closest(candidates, data["ntprobnp"], "lab_time", max(w[1] for w in windows))

    rows, finals = [], {}
    for ecg_days, nt_days in windows:
        r, f = _window_funnel(subsets, ecg_pairs, nt_pairs, af, cfg, ecg_days, nt_days)
        rows += r
        finals[(ecg_days, nt_days)] = f
    return pd.DataFrame(base_rows), pd.DataFrame(rows), finals


def _window_funnel(subsets, ecg_pairs, nt_pairs, af, cfg, ecg_days, nt_days):
    """Window-dependent steps for one combination of time windows."""
    case = cfg["hfpef_case"]
    c1_nt_required = cfg["control1"].get("ntprobnp", "below_threshold") == "below_threshold"
    rows = []
    ecg_sel = ecg_pairs[ecg_pairs.days_apart <= ecg_days].set_index("echo_id")
    nt_sel = nt_pairs[nt_pairs.days_apart <= nt_days].set_index("echo_id")
    ecg_ok, nt_ok = ecg_sel.days_apart, nt_sel.ntprobnp

    def log(group, step, df):
        rows.append(
            {
                "ecg_window_days": ecg_days,
                "ntprobnp_window_days": nt_days,
                "group": group,
                "step": step,
                "patients": df["subject_id"].nunique(),
                "echos": df["echo_id"].nunique(),
                "median_ecg_days_apart": round(ecg_ok.reindex(df.echo_id).median(), 1),
            }
        )

    thr_txt = f"({case['ntprobnp_min_sr']} SR / {case['ntprobnp_min_af']} AF)"
    final = {}
    for g in GROUPS:
        d = subsets[g]
        d = d[d.echo_id.isin(ecg_ok.index)]
        log(g, f"closest ECG within {ecg_days} days", d)
        nt_optional = g == "control1" and not c1_nt_required
        if not nt_optional:
            d = d[d.echo_id.isin(nt_ok.index)]
            log(g, f"NT-proBNP within {nt_days} days", d)
        # NT-proBNP closest in time to the echo; threshold depends on AF (ever coded, proxy)
        d = d.assign(
            nt=d.echo_id.map(nt_ok),
            af=d.subject_id.isin(af),
            ecg_days_apart=d.echo_id.map(ecg_ok),
            ecg_study_id=d.echo_id.map(ecg_sel.study_id),
            ecg_time=d.echo_id.map(ecg_sel.ecg_time),
            ecg_path=d.echo_id.map(ecg_sel.path),
            nt_time=d.echo_id.map(nt_sel.lab_time),
        )
        thr = d.af.map({True: case["ntprobnp_min_af"], False: case["ntprobnp_min_sr"]})
        if nt_optional:  # NT-proBNP not required, but excluded if measured and above threshold
            d = d[d.nt.isna() | (d.nt < thr)]
            log(g, f"NT-proBNP missing or below threshold {thr_txt}", d)
        elif g == "control1":
            d = d[d.nt < thr]
            log(g, f"NT-proBNP below threshold {thr_txt}", d)
        else:
            d = d[d.nt > thr]
            log(g, f"NT-proBNP above threshold {thr_txt}", d)
        final[g] = d
    for g in ["control1", "control2"]:  # one label per patient: cases win
        c = final[g]
        final[g] = c[~c.subject_id.isin(final["case"].subject_id)]
        log(g, "not also a case", final[g])
    for g in GROUPS:
        d = final[g]
        log(g, "FINAL", d)
        log(g, "  of these: AF ever coded", d[d.af])
    c = final["case"]
    log("case", "  of these: E/e' and TR velocity available", c[c.has_ee & c.has_tr])
    return rows, final
