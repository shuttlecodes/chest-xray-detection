import time

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from cxr.models.pca import pca_features, stack_scores, standardised

prepare = pca_features


def _fit_finding(config, x_train, y, x_val, x_test):
    if y.sum() == 0:
        return np.zeros(len(x_val)), np.zeros(len(x_test))
    weight = "balanced" if config["class_weight"] == "balanced" else None
    model = LogisticRegression(C=config["C"], class_weight=weight, max_iter=3000)
    model.fit(x_train, y)
    return model.decision_function(x_val), model.decision_function(x_test)


def fit(config, features, data, train, val, seed):
    x_train, x_val, x_test = standardised(features, config["n_pca"])
    y_train = data.labels[train]

    start = time.time()
    results = Parallel(n_jobs=-1)(
        delayed(_fit_finding)(config, x_train, y, x_val, x_test) for y in y_train.T
    )
    info = {"n_train": len(train), "train_time_s": time.time() - start}
    return *stack_scores(results), info
