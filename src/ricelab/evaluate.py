"""Scoring every model the same way, on both test sets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def predictions(model, dataloader, device: str = "cuda"):
    """``(probabilities, true labels)`` for a whole loader."""
    model.eval()
    probs, truth = [], []
    with torch.inference_mode():
        for x, y, _ in dataloader:
            out = model(x.to(device))
            out = out[0] if isinstance(out, tuple) else out
            probs.append(torch.softmax(out.float(), 1).cpu().numpy())
            truth.append(y.numpy())
    return np.concatenate(probs), np.concatenate(truth)


def score(probs: np.ndarray, truth: np.ndarray, k: int = 3) -> dict:
    """Accuracy, macro F1, balanced accuracy and top-k accuracy.

    Macro F1 counts every disease equally, so a common class cannot hide a failure.
    Top-k is what a user experiences when the app shows a short list of possibilities
    rather than one answer.
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score

    pred = probs.argmax(1)
    best_k = np.argsort(-probs, axis=1)[:, :k]
    return {
        "accuracy": (pred == truth).mean(),
        "macro F1": f1_score(truth, pred, average="macro", zero_division=0),
        "balanced accuracy": balanced_accuracy_score(truth, pred),
        f"top-{k} accuracy": (best_k == truth[:, None]).any(1).mean(),
    }


def compare(models: dict, loaders: dict, device: str = "cuda"):
    """Score every model on every loader.

    ``loaders`` maps a test-set name to a DataLoader, for example
    ``{"same collections": test_dl, "unseen collection": unseen_dl}``.
    Returns ``(table, stored)``, where ``stored[(model, where)]`` is ``(probs, truth)``.
    """
    rows, stored = [], {}
    for name, model in models.items():
        row = {"model": name}
        for where, dataloader in loaders.items():
            probs, truth = predictions(model, dataloader, device)
            stored[(name, where)] = (probs, truth)
            for metric, value in score(probs, truth).items():
                row[f"{metric} ({where})"] = value
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    first = [c for c in table.columns if "unseen" in c and "macro F1" in c]
    return (table.sort_values(first[0], ascending=False) if first else table), stored


def report(probs: np.ndarray, truth: np.ndarray, classes) -> str:
    from sklearn.metrics import classification_report

    return classification_report(truth, probs.argmax(1), labels=range(len(classes)),
                                 target_names=list(classes), zero_division=0, digits=3)


def confusion_figure(stored: dict, model: str, classes, path=None):
    """Confusion matrices side by side, one per test set."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    wheres = [w for (m, w) in stored if m == model]
    fig, axes = plt.subplots(1, len(wheres), figsize=(6.5 * len(wheres), 5.2), squeeze=False)
    for ax, where in zip(axes[0], wheres):
        probs, truth = stored[(model, where)]
        cm = confusion_matrix(truth, probs.argmax(1), labels=range(len(classes)))
        shown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(shown, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if shown[i, j] > 0.5 else "black")
        ax.set_title(f"{where}\n(rows = true disease)", fontsize=10)
    fig.suptitle(f"Confusion matrices - {model}")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def comparison_figure(table: pd.DataFrame, path=None, leaky_claim: float | None = None):
    """Each metric as paired bars: the easy test set against the honest one."""
    import matplotlib.pyplot as plt

    metrics = [m for m in ["accuracy", "macro F1"]
               if any(c.startswith(m + " (") for c in table.columns)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.5 * len(metrics), 5), squeeze=False)
    at = np.arange(len(table.index))
    for ax, metric in zip(axes[0], metrics):
        for offset, where in [(0.2, "same collections"), (-0.2, "unseen collection")]:
            column = f"{metric} ({where})"
            if column in table:
                ax.barh(at + offset, table[column], 0.38, label=where)
        ax.set_yticks(at)
        ax.set_yticklabels(table.index, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(metric)
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        if leaky_claim:
            ax.axvline(leaky_claim, ls="--", c="crimson")
    fig.suptitle("Every model, both test sets")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig
