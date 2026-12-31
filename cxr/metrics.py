import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from cxr.config import TARGET_SENSITIVITY

THRESHOLD_METRICS = [
    "test_sens",
    "test_spec",
    "test_prec",
    "test_f1",
    "test_sens_at_target",
    "test_spec_at_sens",
]


def _has_both_classes(y):
    return 0 < y.sum() < len(y)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def auroc(y, scores):
    return roc_auc_score(y, scores) if _has_both_classes(y) else np.nan


def average_precision(y, scores):
    return average_precision_score(y, scores) if _has_both_classes(y) else np.nan


def macro_auroc(y, scores):
    return float(np.nanmean([auroc(y[:, j], scores[:, j]) for j in range(y.shape[1])]))


def best_f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return thresholds[np.argmax(f1)]


def sensitivity_threshold(y, scores, target=TARGET_SENSITIVITY):
    """Highest threshold that reaches the target sensitivity."""
    _, sensitivity, thresholds = roc_curve(y, scores)
    return thresholds[np.argmax(sensitivity >= target)]


def confusion_metrics(y, scores, threshold):
    predicted, actual = scores >= threshold, y == 1
    tp = (predicted & actual).sum()
    fp = (predicted & ~actual).sum()
    fn = (~predicted & actual).sum()
    tn = (~predicted & ~actual).sum()
    return {
        "sens": _ratio(tp, tp + fn),
        "spec": _ratio(tn, tn + fp),
        "prec": _ratio(tp, tp + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }


def evaluate_finding(y_val, val_scores, y_test, test_scores):
    """Test metrics for one finding, with thresholds chosen on validation."""
    result = {
        "val_auroc": auroc(y_val, val_scores),
        "val_ap": average_precision(y_val, val_scores),
        "test_auroc": auroc(y_test, test_scores),
        "test_ap": average_precision(y_test, test_scores),
    }
    if not _has_both_classes(y_val):
        return result | dict.fromkeys(THRESHOLD_METRICS, np.nan)

    threshold = best_f1_threshold(y_val, val_scores)
    at_f1 = confusion_metrics(y_test, test_scores, threshold)
    result |= {f"test_{name}": value for name, value in at_f1.items()}

    threshold = sensitivity_threshold(y_val, val_scores)
    at_target = confusion_metrics(y_test, test_scores, threshold)
    result["test_sens_at_target"] = at_target["sens"]
    result["test_spec_at_sens"] = at_target["spec"]
    return result


def evaluate(y_val, val_scores, y_test, test_scores):
    """Return each metric as a per-finding list plus its macro average."""
    findings = [
        evaluate_finding(y_val[:, j], val_scores[:, j], y_test[:, j], test_scores[:, j])
        for j in range(y_val.shape[1])
    ]
    per_finding = {
        name: [float(finding[name]) for finding in findings] for name in findings[0]
    }
    macro = {
        f"macro_{name}": float(np.nanmean(values))
        for name, values in per_finding.items()
    }
    return per_finding | macro


def mean_ci(values):
    """Mean and half-width of the 95% t-interval, ignoring NaNs."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return values[0], np.nan
    half_width = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return values.mean(), half_width


def mean_ci_columns(values):
    """Apply mean_ci to each column of a (seeds, n) array."""
    means, half_widths = zip(*(mean_ci(column) for column in np.asarray(values).T))
    return np.array(means), np.array(half_widths)
