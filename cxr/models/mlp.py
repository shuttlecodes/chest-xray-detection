import torch
from torch import nn

from cxr.config import FINDINGS, SMALL_SIZE
from cxr.data import PixelScaler
from cxr.models.training import DEVICE, predict, train_network

LEARNING_RATE = 1e-3
BATCH_SIZE = 256
EVAL_BATCH_SIZE = 4096


def build(width, depth):
    layers, n_inputs = [], SMALL_SIZE**2
    for _ in range(depth):
        layers += [nn.Linear(n_inputs, width), nn.ReLU()]
        n_inputs = width
    return nn.Sequential(*layers, nn.Linear(n_inputs, len(FINDINGS)))


def prepare(data, train, val, seed):
    """Load every pixel onto the device, in half precision to save GPU memory."""

    def to_device(x):
        return torch.from_numpy(x).to(DEVICE, torch.float16)

    x_train = data.pixels(train)
    scaler = PixelScaler().fit(x_train)
    return {
        "x_train": to_device(scaler.transform(x_train)),
        "y_train": torch.from_numpy(data.labels[train]).to(DEVICE),
        "x_val": to_device(scaler.transform(data.pixels(val))),
        "x_test": to_device(scaler.transform(data.pixels(data.test_idx))),
    }


def fit(config, inputs, data, train, val, seed):
    model = build(config["width"], config["depth"]).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=config["weight_decay"]
    )
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def train_batches():
        order = torch.randperm(len(train), device=DEVICE, generator=generator)
        for batch in order.split(BATCH_SIZE):
            yield inputs["x_train"][batch].float(), inputs["y_train"][batch]

    def eval_batches(part):
        return (x.float() for x in inputs[part].split(EVAL_BATCH_SIZE))

    info = train_network(
        model,
        optimizer,
        train_batches,
        lambda: eval_batches("x_val"),
        data.labels[val],
        data.budget.mlp_epochs,
        data.budget.mlp_patience,
    )
    val_scores = predict(model, eval_batches("x_val"))
    test_scores = predict(model, eval_batches("x_test"))
    return val_scores, test_scores, {"n_train": len(train), **info}
