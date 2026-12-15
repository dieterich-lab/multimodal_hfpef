"""Train and evaluate baseline models on MIMIC-IV (logistic regression and LightGBM).

For every task x feature set x model: fit on the train split (hyperparameters chosen inside
train), predict the evaluation split (`evaluate_on`: val during development, test once at the
end) and report AUROC / AUPRC with bootstrap 95% CIs, overall and in subsets:
ECGs without / with AF, age groups, and "clear cases" (NT-proBNP well above the threshold).
Paired comparisons (`comparisons:`) give the AUROC difference between two feature sets on the
same patients, with a bootstrap 95% CI (e.g. does the ECG add anything beyond age + sex?).

Outputs in the run folder (small; predictions are patient-level and stay in outputs/):
    metrics.csv                 one row per task / feature set / model / subgroup
                                (risk scores such as H2FPEF are added as their own "model")
    predictions_<split>.csv     subject_id, task, feature_set, model, y, p
    lightgbm_importance.csv     feature importance (gain) per task and feature set
    comparisons.csv             paired AUROC differences between feature sets
    shortcut_summary.csv        (with `care_setting: true`) % per group: care setting at the ECG
                                and missing values (aggregate only)

ECG foundation models (configs/baseline_ecg_embed_mimic.yaml): `embedding_files` adds the frozen
embeddings of the index ECG (ecgf_emb_*, ecgf_dx_*, hub_emb_*; scripts/extract_ecg_embeddings.py).
Fine-tuned ECG model (configs/finetune_fusion_mimic.yaml): `prediction_file` adds its output per
task as ecgft_logit (scripts/finetune_ecg.py; cross-fitted on train, so usable for late fusion;
a list of files is joined, e.g. test outputs from scripts/predict_ecg_finetune.py).

Shortcut check (configs/shortcut_mimic.yaml): does the model learn HOW a patient was treated
instead of the disease? Extra columns available to feature sets:
    miss_<feature>   1 = clinical value missing (e.g. lab not measured in the last year)
    setting_<name>   care setting at the ECG: icu / ed / inpatient / outpatient
A feature set {include: [...], missing_indicator: false} uses median imputation only (no
"was missing" information, also for LightGBM), and results are also reported per care setting.

Run:  sbatch --job-name=baseline scripts/job.sh scripts/train_baseline_mimic.py \
          configs/baseline_mimic.yaml
"""

import argparse
import fnmatch

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from multimodal_hfpef.mimic import CARE_SETTINGS, care_setting
from multimodal_hfpef.paths import PROCESSED
from multimodal_hfpef.run import start_run

FORBIDDEN = ("lvef", "ntprobnp", "bnp", "nyha", "label_")  # label variables: never features


def select_columns(columns, spec):
    """spec = list of names/patterns, or {include: [...], exclude: [...]}."""
    include = spec["include"] if isinstance(spec, dict) else spec
    exclude = spec.get("exclude", []) if isinstance(spec, dict) else []
    cols = [
        c
        for c in columns
        if any(fnmatch.fnmatch(c, p) for p in include)
        and not any(fnmatch.fnmatch(c, p) for p in exclude)
    ]
    bad = [c for c in cols if any(f in c.lower() for f in FORBIDDEN)]
    if bad:
        raise ValueError(f"label variables selected as features: {bad}")
    return cols


def fit_logreg(X, y, cfg, seed, missing_indicator=True):
    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=missing_indicator),
        StandardScaler(),
        LogisticRegressionCV(Cs=cfg["C_grid"], cv=cv, scoring="roc_auc", max_iter=cfg["max_iter"]),
    )
    return model.fit(X, y)


def fit_lightgbm(X, y, cfg, seed):
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=cfg["early_stopping_fraction"], stratify=y, random_state=seed
    )
    model = lgb.LGBMClassifier(**cfg["params"], random_state=seed, verbose=-1)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_stop, y_stop)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)],
    )
    return model


def bootstrap_ci(y, p, metric, n, rng):
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(metric(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def paired_delta(y, p1, p2, n, rng):
    """AUROC(p2) - AUROC(p1) on the same patients, bootstrap 95% CI and two-sided p-value."""
    y, p1, p2 = np.asarray(y), np.asarray(p1), np.asarray(p2)
    if len(y) == 0 or y.min() == y.max():  # e.g. a care setting without cases or controls
        return np.nan, np.nan, np.nan, np.nan
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            deltas.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_value = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return roc_auc_score(y, p2) - roc_auc_score(y, p1), lo, hi, p_value


def make_subsets(ev, y_ev, cfg):
    """Boolean masks (aligned with ev) for the evaluation subsets."""
    sub_col = cfg["subgroup_column"]
    subsets = {
        "all": np.ones(len(ev), bool),
        "no AF on ECG": (ev[sub_col] == 0).to_numpy(),
        "AF on ECG": (ev[sub_col] == 1).to_numpy(),
    }
    ex = cfg["extra_subsets"]
    for lo, hi in ex["age_groups"]:
        subsets[f"age {lo}-{hi - 1}"] = ev.clin_age.between(lo, hi - 1).to_numpy()
    sc = ex["clear_cases"]  # cases far above the label threshold, all controls kept
    thr = np.where(ev.af_ever, sc["ntprobnp_af"], sc["ntprobnp_sr"])
    subsets["clear cases only"] = ((y_ev == 0) | (ev.label_ntprobnp > thr)).to_numpy()
    if "care_setting" in ev:
        for s in CARE_SETTINGS:
            subsets[f"setting: {s}"] = (ev.care_setting == s).to_numpy()
        subsets["setting: hospital (icu/ed/inpatient)"] = (
            ev.care_setting != "outpatient"
        ).to_numpy()
    return subsets


def evaluate(y, p, n_boot, rng, probabilities=True):
    """AUROC / AUPRC with bootstrap CIs; Brier score only for probabilities (not for scores)."""
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": len(y), "n_pos": int(y.sum())}
    if y.min() == y.max():
        return out
    for name, metric in [("auroc", roc_auc_score), ("auprc", average_precision_score)]:
        lo, hi = bootstrap_ci(y, p, metric, n_boot, rng)
        out.update({name: metric(y, p), f"{name}_lo": lo, f"{name}_hi": hi})
    if probabilities:
        out["brier"] = brier_score_loss(y, p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_mimic.yaml")
    cfg, run_dir = start_run(ap.parse_args().config)
    seed, split_eval = cfg["seed"], cfg["evaluate_on"]
    rng = np.random.default_rng(seed)

    labels = pd.read_csv(
        PROCESSED / cfg["labels_file"], dtype={"subject_id": str, "ecg_study_id": str}
    )
    feats = pd.read_csv(PROCESSED / cfg["features_file"], dtype={"subject_id": str})
    # label_ntprobnp / af_ever are used ONLY to define evaluation subsets, never as features
    # (not ecg_time: it would match the "ecg_*" feature pattern)
    keep = ["subject_id", "group", "split", "label_ntprobnp", "af_ever", *cfg["tasks"]]
    df = labels[keep].merge(feats, on="subject_id")
    # ECG foundation-model features (scripts/extract_ecg_embeddings.py), matched by ECG study
    # ("study_id", not "ecg_study_id": that would match the "ecg_*" feature pattern)
    for f in cfg.get("embedding_files") or []:
        emb = pd.read_parquet(PROCESSED / f).drop(columns=["subject_id", "read_ok", "n_nan_leads"])
        df["study_id"] = df.subject_id.map(labels.set_index("subject_id").ecg_study_id)
        df = df.merge(emb, on="study_id", how="left").drop(columns="study_id")
    # Fine-tuned ECG model (scripts/finetune_ecg.py): one output per task and patient, cross-fitted
    # on train; set per task below as column ecgft_logit
    ft = None
    if cfg.get("prediction_file"):
        files = cfg["prediction_file"]  # one file or a list (e.g. train/val + test)
        files = [files] if isinstance(files, str) else files
        ft = pd.concat([pd.read_csv(PROCESSED / f, dtype={"subject_id": str}) for f in files])
        if ft.duplicated(["subject_id", "task"]).any():
            raise ValueError("prediction_file: a patient has more than one output per task")
        df["ecgft_logit"] = np.nan
    # Missing-value flags (only used by feature sets that ask for miss_*)
    for c in [c for c in feats.columns if c.startswith("clin_") and feats[c].isna().any()]:
        df[f"miss_{c.removeprefix('clin_')}"] = df[c].isna().astype(int)
    if cfg.get("care_setting"):  # where was the patient when the ECG was recorded?
        idx = labels[["subject_id"]].assign(index_time=pd.to_datetime(labels.ecg_time))
        df["care_setting"] = df.subject_id.map(care_setting(idx)).to_numpy()
        for s in CARE_SETTINGS:
            df[f"setting_{s}"] = (df.care_setting == s).astype(int)
        flags = [c for c in df.columns if c.startswith(("setting_", "miss_"))]
        summary = (df.groupby("group")[flags].mean().T * 100).round(1)
        summary.to_csv(run_dir / "shortcut_summary.csv")
        print("% of patients per group (care setting at the ECG, missing values):")
        print(summary.to_string(), "\n", flush=True)

    metrics, preds, importance, comparisons = [], [], [], []
    for task in cfg["tasks"]:
        d = df[df[task].notna()]
        if ft is not None:
            ft_task = ft[ft.task == task].set_index("subject_id").ecgft_logit
            d = d.assign(ecgft_logit=d.subject_id.map(ft_task))
            n_miss = d[d.split.isin(["train", split_eval])].ecgft_logit.isna().sum()
            if n_miss:
                raise ValueError(f"{task}: {n_miss} patients without fine-tuned ECG output")
        train, ev = d[d.split == "train"], d[d.split == split_eval]
        y_tr, y_ev = train[task].astype(int), ev[task].astype(int)
        subsets = make_subsets(ev, y_ev, cfg)
        task_preds = {}
        # Risk scores: fair comparison = all models also evaluated on patients with the score
        scores = [s for s, tasks in (cfg.get("risk_scores") or {}).items() if task in tasks]
        for sc in scores:
            subsets[f"{sc} available"] = ev[sc].notna().to_numpy()
        for fs_name, patterns in cfg["feature_sets"].items():
            cols = select_columns(df.columns, patterns)
            mi = patterns.get("missing_indicator", True) if isinstance(patterns, dict) else True
            X_tr, X_ev = train[cols], ev[cols]
            if not mi:  # no "was missing" information: impute with the train median
                med = X_tr.median()
                X_tr, X_ev = X_tr.fillna(med), X_ev.fillna(med)
            for model_name in cfg["models"]:
                if model_name == "logreg":
                    model = fit_logreg(X_tr, y_tr, cfg["logreg"], seed, mi)
                else:
                    model = fit_lightgbm(X_tr, y_tr, cfg["lightgbm"], seed)
                    importance += [
                        {"task": task, "feature_set": fs_name, "feature": c, "gain": g}
                        for c, g in zip(
                            cols, model.booster_.feature_importance("gain"), strict=True
                        )
                    ]
                p = model.predict_proba(X_ev)[:, 1]
                task_preds[(fs_name, model_name)] = p
                for sub_name, mask in subsets.items():
                    r = evaluate(y_ev[mask], p[mask], cfg["bootstrap_samples"], rng)
                    metrics.append(
                        {
                            "task": task,
                            "feature_set": fs_name,
                            "model": model_name,
                            "n_features": len(cols),
                            "split": split_eval,
                            "subset": sub_name,
                            **r,
                        }
                    )
                preds.append(
                    pd.DataFrame(
                        {
                            "subject_id": ev.subject_id,
                            "task": task,
                            "feature_set": fs_name,
                            "model": model_name,
                            "y": y_ev,
                            "p": p,
                        }
                    )
                )
                print(f"done: {task} / {fs_name} / {model_name}", flush=True)
        for first, second in cfg["comparisons"]:
            for model_name in cfg["models"]:
                for sub_name in ["all", *cfg["comparison_subsets"]]:
                    mask = subsets[sub_name]
                    d_auc, lo, hi, pv = paired_delta(
                        y_ev[mask],
                        task_preds[(first, model_name)][mask],
                        task_preds[(second, model_name)][mask],
                        cfg["bootstrap_samples"],
                        rng,
                    )
                    comparisons.append(
                        {
                            "task": task,
                            "model": model_name,
                            "subset": sub_name,
                            "comparison": f"{second} vs {first}",
                            "delta_auroc": d_auc,
                            "delta_lo": lo,
                            "delta_hi": hi,
                            "p_value": pv,
                        }
                    )
        for sc in scores:  # the score itself is the prediction (no training)
            p = ev[sc].to_numpy(dtype=float)
            for sub_name, mask in subsets.items():
                mask = mask & ~np.isnan(p)
                r = evaluate(y_ev[mask], p[mask], cfg["bootstrap_samples"], rng, False)
                metrics.append(
                    {
                        "task": task,
                        "feature_set": "risk_score",
                        "model": sc,
                        "n_features": 0,
                        "split": split_eval,
                        "subset": sub_name,
                        **r,
                    }
                )

    m = pd.DataFrame(metrics).round(3)
    m.to_csv(run_dir / "metrics.csv", index=False)
    pd.concat(preds).to_csv(run_dir / f"predictions_{split_eval}.csv", index=False)
    if importance:  # only when LightGBM was trained
        pd.DataFrame(importance).to_csv(run_dir / "lightgbm_importance.csv", index=False)
    comp = pd.DataFrame(comparisons).round(3)
    comp.to_csv(run_dir / "comparisons.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    m["AUROC (95% CI)"] = m.apply(
        lambda r: f"{r.auroc:.3f} ({r.auroc_lo:.3f}-{r.auroc_hi:.3f})", axis=1
    )
    m["AUPRC (95% CI)"] = m.apply(
        lambda r: f"{r.auprc:.3f} ({r.auprc_lo:.3f}-{r.auprc_hi:.3f})", axis=1
    )
    show = ["task", "subset", "feature_set", "model", "n", "n_pos", "AUROC (95% CI)"]
    print(m[[*show, "AUPRC (95% CI)"]].to_string(index=False))
    print("\nPaired AUROC differences (second minus first, same patients):")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
