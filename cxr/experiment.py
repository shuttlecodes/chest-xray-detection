import json

import numpy as np
import torch

from cxr.config import FINDINGS, config_key, sweep
from cxr.metrics import evaluate
from cxr.models import MODELS


def run_path(runs_dir, model, key, seed):
    return runs_dir / f"{model}__{key}__seed{seed}.json"


def scores_path(path):
    return path.with_name(f"{path.stem}_scores.npz")


def run_sweep(model, data, runs_dir):
    """Run every configuration and seed, skipping any that already have a result."""
    runs_dir.mkdir(parents=True, exist_ok=True)

    for seed in range(data.budget.n_seeds):
        pending = [
            config
            for config in sweep(model)
            if not run_path(runs_dir, model, config_key(config), seed).exists()
        ]
        if not pending:
            continue

        train, val = data.split(seed)
        inputs = MODELS[model].prepare(data, train, val, seed)
        for config in pending:
            run(model, config, inputs, data, train, val, seed, runs_dir)


def run(model, config, inputs, data, train, val, seed, runs_dir):
    np.random.seed(seed)
    torch.manual_seed(seed)
    val_scores, test_scores, info = MODELS[model].fit(
        config, inputs, data, train, val, seed
    )
    metrics = evaluate(data.labels[val], val_scores, data.test_labels, test_scores)

    key = config_key(config)
    path = run_path(runs_dir, model, key, seed)
    np.savez_compressed(scores_path(path), test_scores=test_scores.astype(np.float16))
    record = {
        "algo": model,
        "config": config,
        "config_key": key,
        "seed": seed,
        "labels": FINDINGS,
        "n_val": len(val),
        "n_test": len(data.test_idx),
        "metrics": metrics,
        **info,
    }
    path.write_text(json.dumps(record))
    print(
        f"{model} seed {seed} {key}: val AUROC {metrics['macro_val_auroc']:.3f}, "
        f"{info['train_time_s']:.0f}s"
    )
