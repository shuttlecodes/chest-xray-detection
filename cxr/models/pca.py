import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cxr.data import PixelScaler

MAX_COMPONENTS = 200
CHUNK = 8192


def pca_features(data, train, val, seed):
    """Project images onto components fitted on this seed's training images.

    Cached on disk so logistic regression and the SVM can share them.
    """
    path = data.dir / f"pca_{data.budget.name}_seed{seed}.npz"
    if path.exists():
        return dict(np.load(path))

    x = data.pixels(train)
    scaler = PixelScaler().fit(x)
    x = scaler.transform(x)
    pca = PCA(MAX_COMPONENTS, svd_solver="randomized", random_state=seed).fit(x)

    def project(idx):
        chunks = [idx[i : i + CHUNK] for i in range(0, len(idx), CHUNK)]
        return np.concatenate(
            [pca.transform(scaler.transform(data.pixels(chunk))) for chunk in chunks]
        ).astype(np.float32)

    features = {
        "train": pca.transform(x).astype(np.float32),
        "val": project(val),
        "test": project(data.test_idx),
    }
    np.savez(path, **features)
    return features


def standardised(features, n_components):
    scaler = StandardScaler().fit(features["train"][:, :n_components])
    return [
        scaler.transform(features[part][:, :n_components]).astype(np.float32)
        for part in ("train", "val", "test")
    ]


def stack_scores(results):
    """Turn per-finding (val, test) score pairs into two (images, findings) arrays."""
    val, test = zip(*results)
    return np.stack(val, axis=1), np.stack(test, axis=1)
