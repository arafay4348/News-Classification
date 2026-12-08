"""
test.py - Final evaluation on the test set (Step 9), with the saved best_model.pt.

The test set was never used for training or for choosing the best epoch, so its score
is the honest estimate of how the classifier does on new articles.

Saves (Model_Result/):
  summary.json            "test" section: accuracy, macro-F1, per-category scores
  test_predictions.csv    every test article: true, predicted, confidence, correct
  classification_report.txt
  plots/confusion_matrix_test.png
"""

import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from transformers import AutoTokenizer

from dataset import NewsDataset, get_device, load_split, make_loader, project_path, save_json
from eval import compute_metrics, plot_confusion, predict
from model import NewsClassifier


def load_best(cfg):
    ck = torch.load(project_path(cfg["output"]["best_model"]), map_location="cpu",
                    weights_only=False)
    label_map = {int(k): v for k, v in ck["label_map"].items()}
    model = NewsClassifier(ck["model_name"], len(label_map), ck["dropout"])
    model.load_state_dict(ck["model"])
    model.to(get_device(cfg)).eval()
    tokenizer = AutoTokenizer.from_pretrained(ck["model_name"])
    return model, tokenizer, label_map, ck


def run_test(cfg, args, log):
    split = getattr(args, "split", "test")
    model, tokenizer, label_map, ck = load_best(cfg)
    log.info(f"Loaded best model from epoch {ck['epoch']} "
             f"(val macro-F1 {ck['val_metrics']['macro_f1']:.4f}) | scoring the {split} set")
    col, lab = cfg["data"]["text_column"], cfg["data"]["label_column"]
    df = load_split(cfg, split, args.limit)
    ds = NewsDataset(df[col], df[lab], tokenizer, ck["max_length"])
    loader = make_loader(ds, cfg["training"]["eval_batch_size"], tokenizer.pad_token_id, shuffle=False)
    device = get_device(cfg)
    y_true, y_pred, probs, _ = predict(model, loader, None, device,
                                       bool(cfg["training"].get("fp16")) and device.type == "cuda")

    m = compute_metrics(y_true, y_pred, label_map)
    if split != "test":                     # train / val: only the overall scores
        _save_section(cfg, f"evaluation_{split}", {
            "articles": len(df), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"]})
        log.info(f"{split.upper()}: accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} "
                 f"| weighted-F1 {m['weighted_f1']:.4f}  ({len(df):,} articles)")
        return
    # clear vs unclear articles: margin from Step 6 (distance to the 2nd nearest cluster)
    clear = (df["margin"] >= df["margin"].median()).values
    m_clear = compute_metrics(y_true[clear], y_pred[clear], label_map)
    m_unclear = compute_metrics(y_true[~clear], y_pred[~clear], label_map)

    rdir = project_path(cfg["output"]["result_dir"])
    out = df[["id", "title", "category"]].copy()
    out["predicted"] = [label_map[i] for i in y_pred]
    out["confidence"] = probs.max(axis=1).round(4)
    out["correct"] = y_true == y_pred
    out.to_csv(os.path.join(rdir, "test_predictions.csv"), index=False, encoding="utf-8")

    ids = sorted(label_map)
    report = classification_report(y_true, y_pred, labels=ids,
                                   target_names=[label_map[i] for i in ids], digits=4, zero_division=0)
    with open(os.path.join(rdir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    plot_confusion(y_true, y_pred, label_map, os.path.join(rdir, "plots", "confusion_matrix_test.png"),
                   "Test set confusion matrix")

    # most common mistakes (true -> predicted)
    wrong = out[~out["correct"]]
    top_errors = (wrong.groupby(["category", "predicted"]).size().sort_values(ascending=False)
                  .head(8).reset_index().values.tolist())

    _save_section(cfg, "test", {
        "best_model_epoch": ck["epoch"],
        "test_articles": len(df),
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
        "per_class": m["per_class"],
        "clear_articles_half": {"accuracy": m_clear["accuracy"], "macro_f1": m_clear["macro_f1"]},
        "unclear_articles_half": {"accuracy": m_unclear["accuracy"], "macro_f1": m_unclear["macro_f1"]},
        "note": "Labels come from clustering + LLM labelling (Step 6-7), not from humans. "
                "'Unclear' = articles that sat between two clusters (low margin in Step 6); "
                "their labels are less certain, so lower scores there are expected.",
        "mean_confidence_correct": round(float(out.loc[out["correct"], "confidence"].mean()), 4),
        "mean_confidence_wrong": round(float(wrong["confidence"].mean()), 4) if len(wrong) else None,
        "top_confusions": [{"true": a, "predicted": b, "count": int(c)} for a, b, c in top_errors],
        "files": ["Model_Result/test_predictions.csv", "Model_Result/classification_report.txt",
                  "Model_Result/plots/confusion_matrix_test.png"],
    })

    log.info("-" * 60)
    log.info(f"TEST: accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | "
             f"weighted-F1 {m['weighted_f1']:.4f}  ({len(df):,} articles)")
    log.info(f"  clear articles   : accuracy {m_clear['accuracy']:.4f} | macro-F1 {m_clear['macro_f1']:.4f}")
    log.info(f"  unclear articles : accuracy {m_unclear['accuracy']:.4f} | macro-F1 {m_unclear['macro_f1']:.4f}")
    for name, c in m["per_class"].items():
        log.info(f"  {name:<20} P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  (n={c['support']})")
    log.info("Most common mistakes (true -> predicted):")
    for a, b, c in top_errors[:5]:
        log.info(f"  {a} -> {b}: {c}")


def _save_section(cfg, section, data):
    """Add one section to Model_Result/summary.json, keep the others."""
    import json
    path = project_path(cfg["output"]["summary_path"])
    summary = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary[section] = data
    save_json(path, summary)


@torch.no_grad()
def predict_texts(cfg, texts, top_k=3):
    """Load the model ONCE and predict many texts. Returns top_k (category, prob) per text."""
    model, tokenizer, label_map, ck = load_best(cfg)
    enc = tokenizer(list(texts), truncation=True, max_length=ck["max_length"],
                    padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
    probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    out = []
    for p in probs:
        order = np.argsort(-p)[:top_k]
        out.append([(label_map[int(i)], float(p[i])) for i in order])
    return out