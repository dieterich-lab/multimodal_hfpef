"""Build the feature table for the MIMIC-IV label table (one row per patient).

Everything is taken from BEFORE (or at) the index ECG (`ecg_time` in the label table), so the
models only see what would be known when the ECG is recorded:
    clin_age, clin_female                demographics
    clin_dx_*                            ICD codes from hospital stays that ENDED before the ECG
    clin_lab_*                           last lab value within lookback_days.labs
    clin_rx_*, clin_has_rx_data          drug classes prescribed within lookback_days.medications
    clin_bmi, clin_sbp, clin_dbp         last outpatient values (omr) within lookback_days.vitals
    clin_n_admissions_1y                 hospital stays that ended in the year before the ECG
    ecg_hr, ecg_pr, ecg_qrs, ecg_qt, ecg_qtc, ecg_*_axis   ECG machine measurements
    ecg_stmt_*                           ECG machine statements (e.g. atrial fibrillation, LVH)
    score_h2fpef                         H2FPEF score: reference baseline only (uses echo values)
    score_rx_*                           excluded drug classes, only for the H2FPEF score
Only clin_* and ecg_* columns are model inputs.
Never features (leakage): LVEF, NT-proBNP/BNP, NYHA, echo values, HF diagnosis codes and
`excluded_drug_classes` (loop diuretics, ARNI).

Output:
    data/processed/<output_file>              patient-level feature table (never overwritten)
    <run folder>/feature_summary.csv          % missing and median/mean per feature and group

Run:  sbatch --job-name=features scripts/job.sh scripts/make_features_mimic.py \
          configs/features_mimic.yaml
"""

import argparse
import csv
import gzip

import numpy as np
import pandas as pd

from multimodal_hfpef.mimic import GROUPS, load_diagnoses, load_echo, load_patients, match_codes
from multimodal_hfpef.paths import MIMIC_ECG, MIMIC_HOSP, PROCESSED
from multimodal_hfpef.run import start_run

# Plausible ranges for ECG machine measurements (values outside = missing, e.g. code 29999)
ECG_RANGES = {
    "ecg_hr": (20, 250),
    "ecg_pr": (50, 400),
    "ecg_qrs": (40, 250),
    "ecg_qt": (200, 700),
    "ecg_qtc": (250, 750),
    "ecg_p_axis": (-180, 360),
    "ecg_qrs_axis": (-180, 360),
    "ecg_t_axis": (-180, 360),
}


def last_before(idx, events, t_col, value_cols, lookback_days, by=None):
    """Last event value per patient (and `by`) within lookback_days before index_time."""
    m = idx[["subject_id", "index_time"]].merge(events, on="subject_id")
    dt = m["index_time"] - m[t_col]
    m = m[(dt >= pd.Timedelta(0)) & (dt <= pd.Timedelta(days=lookback_days))]
    keys = ["subject_id"] + ([by] if by else [])
    return m.sort_values(t_col).groupby(keys)[value_cols].last()


def comorbidities(idx, dx, codes_cfg):
    """clin_dx_<name> = 1 if coded in a hospital stay that ended before the ECG."""
    m = idx[["subject_id", "index_time"]].merge(dx, on="subject_id")
    m = m[m.dischtime < m.index_time]
    out = pd.DataFrame(index=idx.subject_id)
    for name, codes in codes_cfg.items():
        hit = set(m.loc[match_codes(m, codes), "subject_id"])
        out[f"clin_dx_{name}"] = out.index.isin(hit).astype(int)
    return out


def admissions_last_year(idx, days):
    adm = pd.read_csv(
        MIMIC_HOSP / "admissions.csv.gz",
        usecols=["subject_id", "dischtime"],
        dtype={"subject_id": str},
        parse_dates=["dischtime"],
    )
    m = idx[["subject_id", "index_time"]].merge(adm, on="subject_id")
    dt = m.index_time - m.dischtime
    m = m[(dt > pd.Timedelta(0)) & (dt <= pd.Timedelta(days=days))]
    return m.groupby("subject_id").size().rename("clin_n_admissions_1y")


def labs(idx, lab_cfg, days):
    item_to_name = {str(v): k for k, v in lab_cfg.items()}
    if "50963" in item_to_name:
        raise ValueError("NT-proBNP (50963) defines the label and must not be a feature")
    subjects = set(idx.subject_id)
    rows = []
    with gzip.open(MIMIC_HOSP / "labevents.csv.gz", "rt") as f:
        rd = csv.reader(f)
        h = next(rd)
        i_s, i_item, i_t, i_v = (
            h.index(c) for c in ("subject_id", "itemid", "charttime", "valuenum")
        )
        for row in rd:
            if row[i_item] in item_to_name and row[i_v] and row[i_s] in subjects:
                rows.append((row[i_s], item_to_name[row[i_item]], row[i_t], float(row[i_v])))
    ev = pd.DataFrame(rows, columns=["subject_id", "lab", "lab_time", "value"])
    ev["lab_time"] = pd.to_datetime(ev["lab_time"])
    last = last_before(idx, ev, "lab_time", ["value"], days, by="lab")["value"].unstack()
    return last.reindex(columns=list(lab_cfg)).add_prefix("clin_lab_")


def medications(idx, classes, excluded, days):
    """clin_rx_<class> = prescribed in the window. Excluded classes are kept only as
    score_rx_<class> (needed for the H2FPEF score), never as model features."""
    name_to_class = {n: c for c, names in classes.items() for n in names}
    pattern = "|".join(sorted(name_to_class))
    subjects = set(idx.subject_id)
    any_rx, hits = [], []
    for ch in pd.read_csv(
        MIMIC_HOSP / "prescriptions.csv.gz",
        usecols=["subject_id", "starttime", "drug"],
        dtype=str,
        chunksize=2_000_000,
    ):
        ch = ch[ch.subject_id.isin(subjects)]
        any_rx.append(ch[["subject_id", "starttime"]])
        found = ch.drug.fillna("").str.lower().str.findall(pattern)
        h = ch.assign(found=found)[found.str.len() > 0].explode("found")
        hits.append(h[["subject_id", "starttime", "found"]])
    any_rx, hits = pd.concat(any_rx), pd.concat(hits)
    for d in (any_rx, hits):
        d["rx_time"] = pd.to_datetime(d.pop("starttime"))
    hits["cls"] = hits.found.map(name_to_class)

    def within(rx):
        m = idx[["subject_id", "index_time"]].merge(rx, on="subject_id")
        dt = m.index_time - m.rx_time
        return m[(dt >= pd.Timedelta(0)) & (dt <= pd.Timedelta(days=days))]

    out = pd.DataFrame(index=idx.subject_id)
    out["clin_has_rx_data"] = out.index.isin(set(within(any_rx).subject_id)).astype(int)
    h = within(hits)
    for c in classes:
        name = f"score_rx_{c}" if c in excluded else f"clin_rx_{c}"
        out[name] = out.index.isin(set(h.loc[h.cls == c, "subject_id"])).astype(int)
    return out


def vitals(idx, days):
    omr = pd.read_csv(
        MIMIC_HOSP / "omr.csv.gz",
        usecols=["subject_id", "chartdate", "result_name", "result_value"],
        dtype=str,
    )
    omr = omr[omr.subject_id.isin(set(idx.subject_id))]
    omr["t"] = pd.to_datetime(omr.chartdate)
    bmi = omr[omr.result_name.str.startswith("BMI")].assign(
        bmi=lambda d: pd.to_numeric(d.result_value, errors="coerce")
    )
    bmi = bmi[bmi.bmi.between(10, 80)]
    bp = omr[omr.result_name.str.startswith("Blood Pressure")]
    bp = bp.join(bp.result_value.str.extract(r"^(\d+)/(\d+)$").astype(float))
    bp = bp.rename(columns={0: "sbp", 1: "dbp"})
    bp = bp[bp.sbp.between(60, 260) & bp.dbp.between(30, 160)]
    out = pd.DataFrame(index=idx.subject_id)
    out["clin_bmi"] = last_before(idx, bmi, "t", ["bmi"], days)["bmi"]
    out[["clin_sbp", "clin_dbp"]] = last_before(idx, bp, "t", ["sbp", "dbp"], days)
    return out


def ecg_features(labels, statements):
    """Machine measurements and statements of the chosen ECG (matched by study_id)."""
    report_cols = [f"report_{i}" for i in range(18)]
    mm = pd.read_csv(
        MIMIC_ECG / "machine_measurements.csv",
        usecols=[
            "study_id",
            *report_cols,
            "rr_interval",
            "p_onset",
            "qrs_onset",
            "qrs_end",
            "t_end",
            "p_axis",
            "qrs_axis",
            "t_axis",
        ],
        dtype={"study_id": str, **{c: str for c in report_cols}},
    )
    mm = mm[mm.study_id.isin(set(labels.ecg_study_id))].drop_duplicates("study_id")
    f = pd.DataFrame({"study_id": mm.study_id})
    rr = mm.rr_interval.where(mm.rr_interval > 0)
    f["ecg_hr"] = 60000 / rr
    f["ecg_pr"] = mm.qrs_onset - mm.p_onset
    f["ecg_qrs"] = mm.qrs_end - mm.qrs_onset
    f["ecg_qt"] = mm.t_end - mm.qrs_onset
    f["ecg_qtc"] = f.ecg_qt / np.sqrt(rr / 1000)  # Bazett
    for a in ["p_axis", "qrs_axis", "t_axis"]:
        f[f"ecg_{a}"] = mm[a]
    for c, (lo, hi) in ECG_RANGES.items():
        f[c] = f[c].where(f[c].between(lo, hi))
    text = mm[report_cols].fillna("").agg(" ".join, axis=1).str.lower()
    for name, phrases in statements.items():
        f[f"ecg_stmt_{name}"] = text.str.contains("|".join(phrases), regex=True).astype(int)
    f = f.set_index("study_id")
    return (
        labels[["subject_id", "ecg_study_id"]]
        .merge(f, left_on="ecg_study_id", right_index=True, how="left")
        .drop(columns="ecg_study_id")
        .set_index("subject_id")
    )


def add_h2fpef(table, labels, cfg_h):
    """H2FPEF score (Reddy 2018) as a reference baseline. Uses echo values of the index echo,
    so it is stored as score_* (NOT a model input). NaN if any component is missing."""
    echo = load_echo([]).set_index("echo_id").reindex(labels.echo_id)
    echo.index = labels.subject_id
    bmi = table.clin_bmi.fillna(echo.bmi_echo)
    rx = [
        table[f"clin_rx_{c}"] if f"clin_rx_{c}" in table else table[f"score_rx_{c}"]
        for c in cfg_h["antihypertensive_classes"]
    ]
    n_ah = pd.concat(rx, axis=1).sum(axis=1).where(table.clin_has_rx_data == 1)
    af = (table.clin_dx_atrial_fibrillation == 1) | (table.ecg_stmt_atrial_fibrillation == 1)
    gradient = echo.tr_mmhg.fillna(4 * echo.tr_velocity**2)
    pasp = (gradient + cfg_h["rap_mmhg"]).where(gradient.between(0, 150))
    ee = echo.e_over_e_prime

    def flag(cond, value):
        return cond.astype(float).where(value.notna())

    comp = {
        "bmi_over_30": flag(bmi > 30, bmi),
        "two_or_more_antihypertensives": flag(n_ah >= 2, n_ah),
        "atrial_fibrillation": af.astype(float),
        "pasp_over_35_mmhg": flag(pasp > 35, pasp),
        "age_over_60": (table.clin_age > 60).astype(float),
        "e_over_e_prime_over_9": flag(ee > 9, ee),
    }
    w = cfg_h["weights"]
    table["score_h2fpef"] = sum(comp[k] * w[k] for k in w)


def summarise(table, labels):
    g = labels.set_index("subject_id").group.reindex(table.index)
    feats = [c for c in table.columns if c.startswith(("clin_", "ecg_", "score_"))]
    rows = []
    for c in feats:
        row = {"feature": c, "missing_%": round(100 * table[c].isna().mean(), 1)}
        binary = set(table[c].dropna().unique()) <= {0, 1}
        for grp in GROUPS:
            v = table.loc[g == grp, c].dropna()
            row[grp] = round(100 * v.mean(), 1) if binary else round(v.median(), 2)
        row["shown_as"] = "% with 1" if binary else "median"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/features_mimic.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    out_path = PROCESSED / cfg["output_file"]
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists. Use a new output_file name.")
    look = cfg["lookback_days"]

    labels = pd.read_csv(
        PROCESSED / cfg["labels_file"],
        dtype={"subject_id": str, "ecg_study_id": str, "echo_id": str},
        parse_dates=["ecg_time"],
    )
    idx = labels[["subject_id"]].assign(index_time=labels.ecg_time)

    pts = load_patients()
    table = pd.DataFrame(index=labels.subject_id)
    demo = idx.set_index("subject_id")
    table["clin_age"] = (
        demo.index.map(pts.anchor_age).to_numpy()
        + demo.index_time.dt.year.to_numpy()
        - demo.index.map(pts.anchor_year).to_numpy()
    )
    table["clin_female"] = (table.index.map(pts.gender) == "F").astype(int)
    parts = [
        comorbidities(idx, load_diagnoses(), cfg["comorbidities"]),
        labs(idx, cfg["labs"], look["labs"]),
        medications(idx, cfg["drug_classes"], cfg["excluded_drug_classes"], look["medications"]),
        vitals(idx, look["vitals"]),
        admissions_last_year(idx, look["admissions"]),
        ecg_features(labels, cfg["ecg_statements"]),
    ]
    for p in parts:
        table = table.join(p)
    table["clin_n_admissions_1y"] = table["clin_n_admissions_1y"].fillna(0).astype(int)
    add_h2fpef(table, labels, cfg["h2fpef"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.reset_index().to_csv(out_path, index=False)
    summary = summarise(table, labels)
    summary.to_csv(run_dir / "feature_summary.csv", index=False)
    print(f"Feature table: {out_path}  ({table.shape[0]} patients, {table.shape[1]} features)\n")
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
