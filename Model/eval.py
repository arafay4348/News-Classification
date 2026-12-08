"""
eval.py - Run the model on a dataset and measure it.

  predict()          logits -> predicted category + confidence for every article
  compute_metrics()  accuracy, macro-F1, weighted-F1, per-category precision / recall / F1
  plot_confusion()   confusion matrix picture (rows = true, columns = predicted)
  plot_history()     training loss and validation F1 per epoch

Macro-F1 = F1 of every category averaged equally, so small categories count as much
as big ones. It is the main score (better than accuracy when classes are imbalanced).
"""

import os

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

INK, INK_2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"


@torch.no_grad()
def predict(model, loader, loss_fn=None, device="cpu", fp16=False):
    """Returns (true labels, predicted labels, probabilities, mean loss)."""
    model.eval()
    device = torch.device(device)
    use_amp = fp16 and device.type == "cuda"
    y_true, y_pred, probs, losses = [], [], [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch["input_ids"], batch["attention_mask"])
        logits = logits.float()
        if loss_fn is not None:
            losses.append(loss_fn(logits, batch["labels"]).item())
        p = torch.softmax(logits, dim=-1)
        probs.append(p.cpu().numpy())
        y_pred.extend(p.argmax(-1).cpu().tolist())
        y_true.extend(batch["labels"].cpu().tolist())
    mean_loss = float(np.mean(losses)) if losses else None
    return np.array(y_true), np.array(y_pred), np.vstack(probs), mean_loss


def compute_metrics(y_true, y_pred, label_map):
    ids = sorted(label_map)
    names = [label_map[i] for i in ids]
    report = classification_report(y_true, y_pred, labels=ids, target_names=names,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": {n: {"precision": round(report[n]["precision"], 4),
                          "recall": round(report[n]["recall"], 4),
                          "f1": round(report[n]["f1-score"], 4),
                          "support": int(report[n]["support"])} for n in names},
    }


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_confusion(y_true, y_pred, label_map, path, title):
    """Each row shows where the articles of one true category went (row sums to 100%)."""
    plt = _plt()
    if plt is None:
        return False
    ids = sorted(label_map)
    names = [label_map[i] for i in ids]
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(ids)):
        for j in range(len(ids)):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 55 else INK)
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xlabel("Predicted category", fontsize=10, color=INK_2)
    ax.set_ylabel("True category", fontsize=10, color=INK_2)
    ax.set_title(title + " (% of each true category)", fontsize=12, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_history(history, path):
    """Two small charts: loss (train and val) and validation macro-F1, per epoch."""
    plt = _plt()
    if plt is None or not history:
        return False
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(ep, [h["train_loss"] for h in history], color=BLUE, linewidth=2, marker="o", label="train")
    ax.plot(ep, [h["val_loss"] for h in history], color=ORANGE, linewidth=2, marker="o", label="validation")
    ax.set_title("Loss (lower is better)", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(ep, [h["val_macro_f1"] for h in history], color=BLUE, linewidth=2, marker="o")
    for e, h in zip(ep, history):
        ax.annotate(f"{h['val_macro_f1']:.3f}", (e, h["val_macro_f1"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color=INK)
    ax.set_title("Validation macro-F1 (higher is better)", fontsize=11, color=INK, loc="left")
    ax.margins(y=0.25)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=9, color=INK_2)
        ax.set_xticks(ep)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True