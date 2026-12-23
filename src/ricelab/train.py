"""One training loop for every model, with the callbacks the coursework asks for."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn


class EarlyStopping:
    """Stops when the watched value has not improved for ``patience`` epochs."""

    def __init__(self, patience: int = 5, better=lambda new, best: new > best):
        self.patience, self.better = patience, better
        self.best, self.bad = None, 0

    def step(self, value) -> str:
        """Returns ``"improved"``, ``"wait"`` or ``"stop"``."""
        if self.best is None or self.better(value, self.best):
            self.best, self.bad = value, 0
            return "improved"
        self.bad += 1
        return "stop" if self.bad >= self.patience else "wait"


def accuracy_of(model, dataloader, device="cuda") -> float:
    model.eval()
    right = seen = 0
    with torch.inference_mode():
        for x, y, _ in dataloader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            out = out[0] if isinstance(out, tuple) else out
            right += (out.argmax(1) == y).sum().item()
            seen += len(y)
    return right / max(1, seen)


def fit(model, train, valid, epochs: int, lr: float = 3e-4, weight_decay: float = 0.05,
        label_smoothing: float = 0.05, name: str = "model", patience: int = 5,
        extra_loss=None, warmup: int = 1, device: str = "cuda", out_dir: str | Path = ".",
        quiet: bool = False) -> pd.DataFrame:
    """Train with AdamW, one-cycle cosine schedule, label smoothing, gradient clipping
    and mixed precision. Early stopping and best-checkpoint saving act as the callbacks.

    The best weights by validation accuracy are left in ``model``; the history is returned.
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=weight_decay)
    steps = max(1, len(train))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps,
        pct_start=min(0.3, max(0.05, warmup / max(1, epochs))), anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    stopper = EarlyStopping(patience)
    best_state, history = None, []

    for epoch in range(1, epochs + 1):
        model.train()
        total, started = 0.0, time.time()
        for x, y, healthy in train:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            healthy = healthy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                out = model(x)
                loss = extra_loss(out, y, healthy) if extra_loss else loss_fn(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)

        accuracy = accuracy_of(model, valid, device)
        history.append({"epoch": epoch, "loss": total / max(1, len(train.dataset)),
                        "val_acc": accuracy, "lr": sched.get_last_lr()[0],
                        "seconds": round(time.time() - started, 1)})
        verdict = stopper.step(accuracy)
        if verdict == "improved":
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not quiet:
            print(f"{name} epoch {epoch:>2}/{epochs}  loss {history[-1]['loss']:.3f}  "
                  f"val {accuracy:.1%}  {history[-1]['seconds']}s"
                  f"{'  <- best' if verdict == 'improved' else ''}")
        if verdict == "stop":
            if not quiet:
                print(f"{name}: no gain for {patience} epochs, stopping early")
            break

    if best_state:
        model.load_state_dict(best_state)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), Path(out_dir) / f"{name}.pt")
    return pd.DataFrame(history)


def multitask_loss(aux_weight: float = 0.3, label_smoothing: float = 0.05):
    """Disease loss plus a weighted healthy-or-not loss, for a two-headed model."""
    main = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    aux = nn.CrossEntropyLoss()

    def loss(out, y, healthy):
        disease, is_healthy = out
        return main(disease, y) + aux_weight * aux(is_healthy, healthy)

    return loss
