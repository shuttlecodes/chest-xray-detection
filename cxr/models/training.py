"""Training loop shared by the MLP and the CNN."""

import time

import torch
import torch.nn.functional as F

from cxr.metrics import macro_auroc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

torch.backends.cudnn.benchmark = True


def _autocast():
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=USE_AMP)


@torch.no_grad()
def predict(model, batches):
    model.eval()
    outputs = []
    for x in batches:
        with _autocast():
            outputs.append(model(x).float().cpu())
    return torch.cat(outputs).numpy()


def train_network(
    model, optimizer, train_batches, val_batches, y_val, max_epochs, patience
):
    """Train with early stopping on validation AUROC and restore the best weights.

    train_batches and val_batches are functions that return a fresh iterator.
    """
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    history, best_state, best_epoch = [], None, 0
    start = time.time()

    for epoch in range(max_epochs):
        model.train()
        for x, y in train_batches():
            with _autocast():
                logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        score = macro_auroc(y_val, predict(model, val_batches()))
        if not history or score > max(history):
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append(score)
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return {
        "train_time_s": time.time() - start,
        "history": history,
        "epochs_run": len(history),
        "best_epoch": best_epoch + 1,
    }
