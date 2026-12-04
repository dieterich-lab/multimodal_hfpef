"""Train and evaluate baseline models on MIMIC-IV (logistic regression and LightGBM).

For every task x feature set x model: fit on the train split (hyperparameters chosen inside
train), predict the evaluation split (`evaluate_on`: val during development, test once at the
end) and report AUROC / AUPRC with bootstrap 95% CIs, overall and for ECGs without / with AF.

Outputs in the run folder (small; predictions are patient-level and stay in outputs/):
    metrics.csv                 one row per task / feature set / model / subgroup
                                (risk scores such as H2FPEF are added as their own "model")
    predictions_<split>.csv     subject_id, task, feature_set, model, y, p
    lightgbm_importance.csv     feature importance (gain) per task and feature set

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

from multimodal_hfpef.paths import PROCESSED
from multimodal_hfpef.run import start_run

FORBIDDEN = ("lvef", "ntprobnp", "bnp", "nyha", "label_")  # label variables: never features


def select_columns(columns, patterns):
    cols = [c for c in columns if any(fnmatch.fnmatch(c, p) for p in patterns)]
    bad = [c for c in cols if any(f in c.lower() for f in FORBIDDEN)]
    if bad:
        raise ValueError(f"label variables selected as features: {bad}")
    return cols


def fit_logreg(X, y, cfg, seed):
    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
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

    labels = pd.read_csv(PROCESSED / cfg["labels_file"], dtype={"subject_id": str})
    feats = pd.read_csv(PROCESSED / cfg["features_file"], dtype={"subject_id": str})
    df = labels[["subject_id", "split", *cfg["tasks"]]].merge(feats, on="subject_id")
    sub_col = cfg["subgroup_column"]

    metrics, preds, importance = [], [], []
    for task in cfg["tasks"]:
        d = df[df[task].notna()]
        train, ev = d[d.split == "train"], d[d.split == split_eval]
        y_tr, y_ev = train[task].astype(int), ev[task].astype(int)
        subsets = {
            "all": np.ones(len(ev), bool),
            "no AF on ECG": (ev[sub_col] == 0).to_numpy(),
            "AF on ECG": (ev[sub_col] == 1).to_numpy(),
        }
        # Risk scores: fair comparison = all models also evaluated on patients with the score
        scores = [s for s, tasks in cfg["risk_scores"].items() if task in tasks]
        for sc in scores:
            subsets[f"{sc} available"] = ev[sc].notna().to_numpy()
        for fs_name, patterns in cfg["feature_sets"].items():
            cols = select_columns(feats.columns, patterns)
            for model_name in cfg["models"]:
                if model_name == "logreg":
                    model = fit_logreg(train[cols], y_tr, cfg["logreg"], seed)
                else:
                    model = fit_lightgbm(train[cols], y_tr, cfg["lightgbm"], seed)
                    importance += [
                        {"task": task, "feature_set": fs_name, "feature": c, "gain": g}
                        for c, g in zip(
                            cols, model.booster_.feature_importance("gain"), strict=True
                        )
                    ]
                p = model.predict_proba(ev[cols])[:, 1]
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
    pd.DataFrame(importance).to_csv(run_dir / "lightgbm_importance.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    m["AUROC (95% CI)"] = m.apply(
        lambda r: f"{r.auroc:.3f} ({r.auroc_lo:.3f}-{r.auroc_hi:.3f})", axis=1
    )
    m["AUPRC (95% CI)"] = m.apply(
        lambda r: f"{r.auprc:.3f} ({r.auprc_lo:.3f}-{r.auprc_hi:.3f})", axis=1
    )
    show = ["task", "subset", "feature_set", "model", "n", "n_pos", "AUROC (95% CI)"]
    print(m[[*show, "AUPRC (95% CI)"]].to_string(index=False))


if __name__ == "__main__":
    main()
