"""RBF-kernel SVM. Runs on the GPU with cuML, or on the CPU with scikit-learn."""

import time
from functools import cache

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from cxr.models.pca import pca_features, stack_scores, standardised

N_COMPONENTS = 100

prepare = pca_features


@cache
def _load_cuml():
    """Return cuML's SVC and the sign of its scores, or None if it is unavailable."""
    if not torch.cuda.is_available():
        return None
    try:
        import cuml
        from cuml.svm import SVC as CumlSVC
    except ImportError:
        return None

    cuml.set_global_output_type("numpy")

    # Check on toy data that higher scores mean the positive class.
    x = np.random.default_rng(0).normal(size=(400, 5)).astype(np.float32)
    y = (x[:, 0] > 0.5).astype(np.int32)
    probe = CumlSVC(kernel="rbf", C=1.0, gamma=0.2, class_weight={0: 1.0, 1: 2.0})
    scores = np.asarray(probe.fit(x, y).decision_function(x))
    return CumlSVC, 1.0 if roc_auc_score(y, scores) > 0.5 else -1.0


def _class_weights(y):
    n_positive = y.sum()
    n_negative = len(y) - n_positive
    return {0: len(y) / (2 * n_negative), 1: len(y) / (2 * n_positive)}


def _fit_finding(config, gamma, x_train, y, x_val, x_test):
    if y.sum() == 0:
        return np.zeros(len(x_val)), np.zeros(len(x_test))
    model_class, sign = _load_cuml() or (SVC, 1.0)
    model = model_class(
        kernel="rbf",
        C=config["C"],
        gamma=gamma,
        class_weight=_class_weights(y)
        if config["class_weight"] == "balanced"
        else None,
        cache_size=2000,
    ).fit(x_train, y)
    return tuple(sign * np.asarray(model.decision_function(x)) for x in (x_val, x_test))


def fit(config, features, data, train, val, seed):
    x_train, x_val, x_test = standardised(features, N_COMPONENTS)
    use_gpu = _load_cuml() is not None

    # Kernel SVM training time grows roughly with the square of the sample count.
    limit = data.budget.svm_images if use_gpu else data.budget.svm_images_cpu
    rng = np.random.default_rng(seed + 1000)
    subset = np.sort(rng.choice(len(train), min(limit, len(train)), replace=False))
    x_train = x_train[subset]
    y_train = data.labels[train[subset]].astype(np.int32)
    gamma = config["gamma_mult"] / (x_train.shape[1] * x_train.var())

    start = time.time()
    results = Parallel(n_jobs=1 if use_gpu else -1)(
        delayed(_fit_finding)(config, gamma, x_train, y, x_val, x_test)
        for y in y_train.T
    )
    info = {
        "n_train": len(subset),
        "train_time_s": time.time() - start,
        "svm_backend": "cuml" if use_gpu else "sklearn",
    }
    return *stack_scores(results), info
