from dataclasses import dataclass

FINDINGS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]

LARGE_SIZE = 224  # CNN input
SMALL_SIZE = 64  # logistic regression, SVM and MLP input
VAL_FRACTION = 0.10
TARGET_SENSITIVITY = 0.80


@dataclass(frozen=True)
class Budget:
    name: str
    n_seeds: int
    trainval_fraction: float
    max_test_images: int | None
    svm_images: int
    svm_images_cpu: int
    mlp_epochs: int
    mlp_patience: int
    cnn_images: int
    cnn_epochs: int
    cnn_patience: int


BUDGETS = {
    "standard": Budget(
        name="standard",
        n_seeds=5,
        trainval_fraction=1.0,
        max_test_images=None,
        svm_images=20_000,
        svm_images_cpu=5_000,
        mlp_epochs=30,
        mlp_patience=3,
        cnn_images=25_000,
        cnn_epochs=6,
        cnn_patience=2,
    ),
    "smoke": Budget(
        name="smoke",
        n_seeds=2,
        trainval_fraction=0.05,
        max_test_images=3_000,
        svm_images=2_000,
        svm_images_cpu=2_000,
        mlp_epochs=3,
        mlp_patience=2,
        cnn_images=2_000,
        cnn_epochs=1,
        cnn_patience=1,
    ),
}

DEFAULTS = {
    "logreg": {"C": 1.0, "n_pca": 100, "class_weight": "balanced"},
    "svm": {"C": 1.0, "gamma_mult": 1.0, "class_weight": "balanced"},
    "mlp": {"width": 256, "depth": 2, "weight_decay": 1e-4},
    "cnn": {"pretrained": True, "lr": 3e-4, "augment": "flip_rot"},
}

# Swept one parameter at a time around the defaults, not as a full grid.
GRIDS = {
    "logreg": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "n_pca": [50, 100, 200],
        "class_weight": ["none", "balanced"],
    },
    "svm": {
        "C": [0.1, 1.0, 10.0],
        "gamma_mult": [0.1, 1.0, 10.0],
        "class_weight": ["none", "balanced"],
    },
    "mlp": {
        "width": [64, 256, 1024],
        "depth": [1, 2, 3],
        "weight_decay": [0.0, 1e-4, 1e-3],
    },
    "cnn": {
        "pretrained": [True, False],
        "lr": [1e-4, 3e-4, 1e-3],
        "augment": ["none", "flip_rot"],
    },
}


def sweep(model):
    configs = [DEFAULTS[model]]
    for param, values in GRIDS[model].items():
        for value in values:
            config = {**DEFAULTS[model], param: value}
            if config not in configs:
                configs.append(config)
    return configs


def config_key(config):
    return "_".join(f"{name}={config[name]}" for name in sorted(config))
