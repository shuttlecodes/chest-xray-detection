import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from cxr.config import FINDINGS, GRIDS, TARGET_SENSITIVITY
from cxr.experiment import run_path, scores_path
from cxr.metrics import mean_ci, mean_ci_columns
from cxr.results import MODEL_NAMES, per_finding

SHORT_NAMES = {"logreg": "LR", "svm": "SVM", "mlp": "MLP", "cnn": "CNN"}
COLORS = {"logreg": "#257de0", "svm": "#f47230", "mlp": "#00b894", "cnn": "#f2a600"}
MARKERS = {"logreg": "o", "svm": "s", "mlp": "^", "cnn": "D"}
GREY = "#666666"
PARAM_NAMES = {
    "C": "C",
    "n_pca": "PCA components",
    "class_weight": "Class weighting",
    "gamma_mult": "γ (× default)",
    "width": "Hidden width",
    "depth": "Hidden layers",
    "weight_decay": "L2 weight decay",
    "pretrained": "Initialisation",
    "lr": "Learning rate",
    "augment": "Augmentation",
}
VALUE_NAMES = {True: "ImageNet", False: "random", "flip_rot": "flip+rot"}
CHANCE_LINE = {"color": GREY, "lw": 0.8, "ls": "--"}
LEGEND_ABOVE = {
    "loc": "lower center",
    "bbox_to_anchor": (0.5, 1.0),
    "ncol": 2,
    "frameon": False,
}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)


def _value_name(value):
    if isinstance(value, (bool, str)):
        return VALUE_NAMES.get(value, value)
    if 0 < value < 0.01:
        return f"{value:.0e}"
    return str(value)


def _finding_name(finding):
    return finding.replace("_", " ").capitalize()


def parameter_sweeps(sweeps):
    models = list(sweeps["model"].unique())
    fig, axes = plt.subplots(
        len(models), 3, figsize=(7.2, 1.7 * len(models)), sharey="row", squeeze=False
    )
    for row, model in zip(axes, models):
        for ax, param in zip(row, GRIDS[model]):
            points = sweeps[(sweeps["model"] == model) & (sweeps["param"] == param)]
            x = np.arange(len(points))
            ax.errorbar(
                x,
                points["val_auroc"],
                yerr=points["ci95"],
                color=COLORS[model],
                marker=MARKERS[model],
                capsize=3,
            )
            default = points["is_default"].to_numpy()
            ax.plot(
                x[default],
                points["val_auroc"][default],
                marker=MARKERS[model],
                ms=10,
                mfc="none",
                mec="black",
                ls="none",
            )
            ax.set_xticks(x, [_value_name(value) for value in points["value"]])
            ax.set_xlabel(PARAM_NAMES[param])
            ax.margins(x=0.2)
        row[0].set_ylabel(f"{SHORT_NAMES[model]}\nval. macro AUROC")
    fig.tight_layout()
    return fig


def test_comparison(best, prevalence):
    panels = {
        "macro_test_auroc": "AUROC",
        "macro_test_ap": "PR-AUC",
        "macro_test_f1": "F1",
        "macro_test_spec_at_sens": f"Specificity at\nsensitivity {TARGET_SENSITIVITY:.2f}",
    }
    chance = {"macro_test_auroc": 0.5, "macro_test_ap": prevalence.mean()}

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 2.0), sharey=True)
    for ax, (metric, title) in zip(axes, panels.items()):
        for model, runs in best.items():
            mean, ci = mean_ci(runs[metric])
            name = SHORT_NAMES[model]
            ax.bar(name, mean, yerr=ci, color=COLORS[model], width=0.7, capsize=3)
            top = mean + np.nan_to_num(ci) + 0.02
            ax.text(name, top, f"{mean:.2f}", ha="center", fontsize=6.5)
        if metric in chance:
            ax.axhline(chance[metric], **CHANCE_LINE)
        ax.set_title(title)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def auroc_by_finding(best, prevalence):
    order = np.argsort(-prevalence)
    y = np.arange(len(FINDINGS))
    offsets = np.linspace(-0.27, 0.27, len(best))

    fig, ax = plt.subplots(figsize=(3.5, 4.9))
    for offset, (model, runs) in zip(offsets, best.items()):
        mean, ci = mean_ci_columns(per_finding(runs, "test_auroc"))
        ax.errorbar(
            mean[order],
            y + offset,
            xerr=ci[order],
            ls="none",
            marker=MARKERS[model],
            ms=4,
            color=COLORS[model],
            label=MODEL_NAMES[model],
        )
    labels = [f"{_finding_name(FINDINGS[j])} ({prevalence[j]:.1%})" for j in order]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0.5, **CHANCE_LINE)
    ax.set_xlim(right=1.0)
    ax.set_xlabel("Test AUROC")
    ax.grid(axis="y", visible=False)
    ax.legend(**LEGEND_ABOVE)
    return fig


def specificity_by_prevalence(best, prevalence):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for model, runs in best.items():
        mean, ci = mean_ci_columns(per_finding(runs, "test_spec_at_sens"))
        ax.errorbar(
            100 * prevalence,
            mean,
            yerr=ci,
            ls="none",
            marker=MARKERS[model],
            ms=4,
            color=COLORS[model],
            label=MODEL_NAMES[model],
        )
    ax.set_xscale("log")
    ax.set_xlabel("Prevalence in test set (%, log scale)")
    ax.set_ylabel(f"Test specificity at val.-set\nsensitivity {TARGET_SENSITIVITY:.2f}")
    ax.legend(**LEGEND_ABOVE)
    return fig


def learning_curves(best):
    models = [model for model in ("mlp", "cnn") if model in best]
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.6 * len(models), 2.0), squeeze=False
    )
    for ax, model in zip(axes[0], models):
        histories = best[model]["history"].tolist()
        n_epochs = max(map(len, histories))
        padded = [h + [np.nan] * (n_epochs - len(h)) for h in histories]
        mean, ci = mean_ci_columns(padded)
        ci = np.nan_to_num(ci)
        epochs = np.arange(1, n_epochs + 1)
        ax.plot(epochs, mean, color=COLORS[model], marker=MARKERS[model], ms=4)
        ax.fill_between(
            epochs, mean - ci, mean + ci, color=COLORS[model], alpha=0.2, lw=0
        )
        ax.set_title(MODEL_NAMES[model])
        ax.set_xticks(epochs)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val. macro AUROC")
    fig.tight_layout()
    return fig


def _mean_roc(runs, y, finding, runs_dir, grid):
    curves = []
    for run in runs.itertuples():
        path = run_path(runs_dir, run.algo, run.config_key, run.seed)
        scores = np.load(scores_path(path))["test_scores"][:, finding]
        fpr, tpr, _ = roc_curve(y, scores.astype(np.float32))
        curve = np.interp(grid, fpr, tpr)
        curve[0] = 0
        curves.append(curve)
    return mean_ci_columns(curves)


def roc_examples(best, prevalence, test_labels, runs_dir):
    """ROC curves for the most common, a mid-prevalence and the rarest finding."""
    order = np.argsort(-prevalence)
    grid = np.linspace(0, 1, 201)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, j in zip(axes, (order[0], order[len(order) // 2], order[-1])):
        for model, runs in best.items():
            mean, ci = _mean_roc(runs, test_labels[:, j], j, runs_dir, grid)
            ci = np.nan_to_num(ci)
            auroc, auroc_ci = mean_ci(per_finding(runs, "test_auroc")[:, j])
            label = f"{SHORT_NAMES[model]} {auroc:.2f} ± {auroc_ci:.2f}"
            ax.plot(grid, mean, color=COLORS[model], label=label)
            ax.fill_between(
                grid,
                np.clip(mean - ci, 0, 1),
                np.clip(mean + ci, 0, 1),
                color=COLORS[model],
                alpha=0.18,
                lw=0,
            )
        ax.plot([0, 1], [0, 1], **CHANCE_LINE)
        ax.set_aspect("equal")
        ax.set_title(f"{_finding_name(FINDINGS[j])} ({prevalence[j]:.1%} of test)")
        ax.set_xlabel("1 − specificity")
        ax.set_ylabel("Sensitivity")
        ax.legend(frameon=False, loc="lower right", title="AUROC (95% CI)")
    fig.tight_layout()
    return fig
