"""ResNet-18 on 224x224 images."""

import math
import queue
import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from cxr.config import FINDINGS
from cxr.models.training import DEVICE, predict, train_network

BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
MAX_ROTATION = math.radians(10)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def build(pretrained):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(FINDINGS))
    return model.to(DEVICE, memory_format=torch.channels_last)


def random_flip_and_rotate(x):
    n = len(x)
    flip = torch.rand(n, device=DEVICE) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)

    angle = (torch.rand(n, device=DEVICE) * 2 - 1) * MAX_ROTATION
    cos, sin, zero = angle.cos(), angle.sin(), torch.zeros_like(angle)
    rotation = torch.stack([cos, -sin, zero, sin, cos, zero], dim=1).view(n, 2, 3)
    grid = F.affine_grid(rotation, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def to_input(images, augment=False):
    x = images.to(DEVICE, non_blocking=True).float().div_(255).unsqueeze(1)
    if augment:
        x = random_flip_and_rotate(x)
    x = (x.expand(-1, 3, -1, -1) - IMAGENET_MEAN) / IMAGENET_STD
    return x.contiguous(memory_format=torch.channels_last)


def load_batches(data, idx, batch_size, rng=None):
    """Yield (images, labels), reading ahead from disk in a background thread."""
    order = np.arange(len(idx)) if rng is None else rng.permutation(len(idx))
    batches = queue.Queue(maxsize=6)

    def read():
        for start in range(0, len(order), batch_size):
            rows = idx[np.sort(order[start : start + batch_size])]
            images = torch.from_numpy(np.ascontiguousarray(data.large[rows]))
            if DEVICE.type == "cuda":
                images = images.pin_memory()
            batches.put((images, torch.from_numpy(data.labels[rows])))
        batches.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (batch := batches.get()) is not None:
        yield batch


def prepare(data, train, val, seed):
    return None


def fit(config, inputs, data, train, val, seed):
    limit = data.budget.cnn_images
    if limit < len(train):
        rng = np.random.default_rng(seed + 2000)
        train = np.sort(rng.choice(train, limit, replace=False))

    model = build(config["pretrained"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    augment = config["augment"] == "flip_rot"
    rng = np.random.default_rng(seed)

    def train_batches():
        for images, labels in load_batches(data, train, BATCH_SIZE, rng):
            yield to_input(images, augment), labels.to(DEVICE, non_blocking=True)

    def eval_batches(idx):
        return (to_input(x) for x, _ in load_batches(data, idx, EVAL_BATCH_SIZE))

    info = train_network(
        model,
        optimizer,
        train_batches,
        lambda: eval_batches(val),
        data.labels[val],
        data.budget.cnn_epochs,
        data.budget.cnn_patience,
    )
    val_scores = predict(model, eval_batches(val))
    test_scores = predict(model, eval_batches(data.test_idx))
    return val_scores, test_scores, {"n_train": len(train), **info}
