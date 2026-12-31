import json

import numpy as np
import pandas as pd

from cxr.config import DEFAULTS, FINDINGS, GRIDS, config_key
from cxr.metrics import mean_ci, mean_ci_columns

MODEL_NAMES = {
    "logreg": "Logistic regression",
    "svm": "SVM (RBF)",
    "mlp": "MLP",
    "cnn": "CNN (ResNet-18)",
}
TEST_METRICS = [
    "test_auroc",
    "test_ap",
    "test_sens",
    "test_spec",
    "test_prec",
    "test_f1",
    "test_spec_at_sens",
]


def load_runs(runs_dir):
    """One row per run. Per-finding metrics are stored as lists."""
    rows = []
    for path in sorted(runs_dir.glob("*.json")):
        record = json.loads(path.read_text())
        rows.append({**record, **record.pop("metrics")})
    if not rows:
        raise FileNotFoundError(f"No results in {runs_dir}. Run train.py first.")
    return pd.DataFrame(rows)


def select_best(runs):
    """Runs of each model's best configuration, chosen by mean validation AUROC."""
    means = runs.groupby(["algo", "config_key"])["macro_val_auroc"].mean()
    best = {}
    for model in MODEL_NAMES:
        if model in means.index:
            chosen = means[model].idxmax()
            is_best = (runs["algo"] == model) & (runs["config_key"] == chosen)
            best[model] = runs[is_best].sort_values("seed")
    return best


def per_finding(runs, metric):
    """(seeds, findings) array of one metric."""
    return np.array(runs[metric].tolist(), float)


def sweep_table(runs):
    rows = []
    for model in [name for name in MODEL_NAMES if name in set(runs["algo"])]:
        for param, values in GRIDS[model].items():
            for value in values:
                key = config_key({**DEFAULTS[model], param: value})
                chosen = runs[(runs["algo"] == model) & (runs["config_key"] == key)]
                mean, ci = mean_ci(chosen["macro_val_auroc"])
                rows.append(
                    {
                        "model": model,
                        "param": param,
                        "value": value,
                        "is_default": value == DEFAULTS[model][param],
                        "val_auroc": mean,
                        "ci95": ci,
                        "n_seeds": len(chosen),
                    }
                )
    return pd.DataFrame(rows)


def test_summary(best):
    rows = []
    for model, runs in best.items():
        row = {"model": MODEL_NAMES[model], "config": runs["config_key"].iloc[0]}
        for metric in TEST_METRICS:
            row[metric], row[f"{metric}_ci95"] = mean_ci(runs[f"macro_{metric}"])
        row["train_time_s"] = runs["train_time_s"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def per_finding_table(best):
    tables = []
    for model, runs in best.items():
        table = pd.DataFrame({"model": MODEL_NAMES[model], "finding": FINDINGS})
        for metric in TEST_METRICS:
            mean, ci = mean_ci_columns(per_finding(runs, metric))
            table[metric], table[f"{metric}_ci95"] = mean, ci
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
