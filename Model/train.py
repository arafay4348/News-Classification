"""
train.py - Fine-tune the transformer classifier (Step 8b).

Every epoch:
  1. go through the train set in batches: predict -> loss -> backpropagation -> update
  2. measure on the validation set (accuracy, macro-F1)
  3. if macro-F1 is the best so far -> save Model_Result/best_model.pt
  4. save Model_Result/checkpoint/last.pt  (also every `save_every_steps` steps)

Runs on a GPU when there is one (Google Colab), with mixed precision (fp16) for speed.
It can be stopped (Ctrl+C, or Colab disconnects) and continued with --resume: it starts
again from the last saved checkpoint, with the same data order.
"""

import math
import os
import time

import torch
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import (NewsDataset, get_device, load_label_map, load_split, make_loader,
                     project_path, save_json, set_seed, to_device)
from eval import compute_metrics, plot_history, predict
from model import NewsClassifier, count_parameters


def class_weights(labels, n_classes):
    """Rare category -> bigger weight, so the loss does not ignore it (mean weight = 1)."""
    counts = torch.bincount(torch.tensor(list(labels)), minlength=n_classes).float()
    return len(labels) / (n_classes * counts.clamp(min=1))


def make_optimizer(model, tcfg):
    """AdamW. No weight decay on biases and LayerNorm weights (standard for transformers)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        (no_decay if name.endswith("bias") or "LayerNorm" in name or "norm" in name.lower()
         else decay).append(param)
    return torch.optim.AdamW([{"params": decay, "weight_decay": tcfg["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=tcfg["learning_rate"])


def save_checkpoint(path, **state):
    """Write to a .tmp file first, then rename: a stop in the middle never breaks last.pt"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(cfg, args, log):
    tcfg, mcfg, out = cfg["training"], cfg["model"], cfg["output"]
    set_seed(tcfg["seed"])
    if tcfg["num_threads"]:
        torch.set_num_threads(tcfg["num_threads"])
    device = get_device(cfg)
    use_amp = bool(tcfg.get("fp16")) and device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    log.info(f"Device: {device} {('(' + gpu_name + ')') if gpu_name else ''} | "
             f"mixed precision fp16: {use_amp}")

    label_map = load_label_map(cfg)
    n_classes = len(label_map)
    epochs = args.epochs or tcfg["epochs"]

    # ---------------- data ----------------
    tokenizer = AutoTokenizer.from_pretrained(mcfg["name"])
    col, lab = cfg["data"]["text_column"], cfg["data"]["label_column"]
    train_df = load_split(cfg, "train", args.limit)
    val_df = load_split(cfg, "val", args.limit // 5 if args.limit else None)
    train_ds = NewsDataset(train_df[col], train_df[lab], tokenizer, mcfg["max_length"])
    val_ds = NewsDataset(val_df[col], val_df[lab], tokenizer, mcfg["max_length"])
    log.info(f"Train {len(train_ds):,} | Val {len(val_ds):,} | classes {n_classes} | "
             f"texts cut at {mcfg['max_length']} tokens: "
             f"{100 * train_ds.truncated / len(train_ds):.1f}%")
    pad_id = tokenizer.pad_token_id
    val_loader = make_loader(val_ds, tcfg["eval_batch_size"], pad_id, shuffle=False)

    # ---------------- model ----------------
    model = NewsClassifier(mcfg["name"], n_classes, mcfg["dropout"]).to(device)
    total, trainable = count_parameters(model)
    log.info(f"Model {mcfg['name']} | parameters {total / 1e6:.1f}M (trainable {trainable / 1e6:.1f}M)")

    weights = class_weights(train_df[lab], n_classes) if tcfg["use_class_weights"] else None
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    val_loss_fn = nn.CrossEntropyLoss()                 # validation: plain (real class shares)

    optimizer = make_optimizer(model, tcfg)
    steps_per_epoch = math.ceil(len(train_ds) / tcfg["batch_size"])
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(tcfg["warmup_ratio"] * total_steps),
                                                total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # fp16: keeps small gradients alive

    # ---------------- resume ----------------
    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_f1": -1.0,
             "bad_epochs": 0, "history": [], "loss_sum": 0.0, "loss_count": 0}
    last_path = project_path(out["last_checkpoint"])
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        state.update({k: ck[k] for k in state})
        log.info(f"Resumed from epoch {state['epoch'] + 1}, step {state['step_in_epoch']} "
                 f"(best val macro-F1 so far {state['best_f1']:.4f})")
    elif os.path.exists(last_path):
        log.info("A checkpoint exists but --resume was not given: starting from zero")

    def checkpoint(epoch, step_in_epoch):
        save_checkpoint(last_path, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                        epoch=epoch, step_in_epoch=step_in_epoch,
                        global_step=state["global_step"], best_f1=state["best_f1"],
                        bad_epochs=state["bad_epochs"], history=state["history"],
                        loss_sum=state["loss_sum"], loss_count=state["loss_count"])

    log.info(f"Epochs {epochs} | batch {tcfg['batch_size']} | steps/epoch {steps_per_epoch:,} | "
             f"lr {tcfg['learning_rate']} | class weights {'on' if weights is not None else 'off'}")

    # ---------------- training loop ----------------
    t_start = time.time()
    stopped_early = False
    for epoch in range(state["epoch"], epochs):
        loader = make_loader(train_ds, tcfg["batch_size"], pad_id, shuffle=True,
                             seed=tcfg["seed"] + epoch)          # same order after a resume
        skip = state["step_in_epoch"]
        model.train()
        t_epoch, done_now = time.time(), 0
        for i, batch in enumerate(loader):
            if i < skip:
                continue
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits.float(), batch["labels"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            state["loss_sum"] += loss.item()
            state["loss_count"] += 1
            state["global_step"] += 1
            done_now += 1
            step = i + 1
            if step % tcfg["log_every_steps"] == 0 or step == steps_per_epoch:
                sec = (time.time() - t_epoch) / done_now
                eta = (steps_per_epoch - step) * sec / 60
                log.info(f"epoch {epoch + 1}/{epochs} step {step:,}/{steps_per_epoch:,} | "
                         f"loss {state['loss_sum'] / state['loss_count']:.4f} | "
                         f"{sec:.2f}s/step | epoch ETA {eta:.0f} min")
            every = tcfg["save_every_steps"]                     # 0 = only at epoch end
            if every and step % every == 0 and step < steps_per_epoch:
                checkpoint(epoch, step)

        # ---- end of epoch: validate ----
        train_loss = state["loss_sum"] / max(state["loss_count"], 1)
        y_true, y_pred, _, val_loss = predict(model, val_loader, val_loss_fn, device, use_amp)
        m = compute_metrics(y_true, y_pred, label_map)
        state["history"].append({"epoch": epoch + 1, "train_loss": round(train_loss, 4),
                                 "val_loss": round(val_loss, 4), "val_accuracy": m["accuracy"],
                                 "val_macro_f1": m["macro_f1"], "val_weighted_f1": m["weighted_f1"]})
        log.info(f"== epoch {epoch + 1} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
                 f"val acc {m['accuracy']:.4f} | val macro-F1 {m['macro_f1']:.4f}")

        if m["macro_f1"] > state["best_f1"]:
            state["best_f1"], state["bad_epochs"] = m["macro_f1"], 0
            save_checkpoint(project_path(out["best_model"]), model=model.state_dict(),
                            model_name=mcfg["name"], max_length=mcfg["max_length"],
                            dropout=mcfg["dropout"], label_map=label_map, epoch=epoch + 1,
                            val_metrics=m)
            log.info(f"   new best model saved (val macro-F1 {m['macro_f1']:.4f})")
        else:
            state["bad_epochs"] += 1
            log.info(f"   no improvement ({state['bad_epochs']}/{tcfg['early_stopping_patience']})")

        state["loss_sum"], state["loss_count"], state["step_in_epoch"] = 0.0, 0, 0
        checkpoint(epoch + 1, 0)
        if state["bad_epochs"] >= tcfg["early_stopping_patience"]:
            log.info("Early stopping: validation macro-F1 stopped improving")
            stopped_early = True
            break

    # ---------------- save history + summary ----------------
    rdir = project_path(out["result_dir"])
    save_json(os.path.join(rdir, "history.json"), state["history"])
    plot_history(state["history"], os.path.join(rdir, "plots", "training_history.png"))
    best = max(state["history"], key=lambda h: h["val_macro_f1"]) if state["history"] else None
    summary_path = project_path(out["summary_path"])
    summary = {}
    if os.path.exists(summary_path):
        import json
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary["training"] = {
        "model": mcfg["name"] + " (transformer encoder, fine-tuned end to end)",
        "architecture": "encoder -> mean pooling -> dropout -> linear layer ("
                        f"{model.encoder.config.hidden_size} -> {n_classes} categories)",
        "device": str(device) + (f" ({gpu_name})" if gpu_name else ""),
        "mixed_precision_fp16": use_amp,
        "parameters_million": round(total / 1e6, 1),
        "train_articles": len(train_ds), "val_articles": len(val_ds),
        "max_length_tokens": mcfg["max_length"],
        "pct_texts_truncated": round(100 * train_ds.truncated / len(train_ds), 2),
        "hyperparameters": {k: tcfg[k] for k in ("batch_size", "learning_rate", "weight_decay",
                                                 "warmup_ratio", "max_grad_norm", "seed")}
                           | {"epochs_planned": epochs, "optimizer": "AdamW",
                              "scheduler": "linear warmup + linear decay"},
        "imbalance_handling": "weighted cross-entropy (weights from the train set)"
                              if weights is not None else "none",
        "class_weights": {label_map[i]: round(float(w), 4) for i, w in enumerate(weights)}
                         if weights is not None else None,
        "early_stopping": {"patience_epochs": tcfg["early_stopping_patience"],
                           "stopped_early": stopped_early},
        "history": state["history"],
        "best_epoch": best["epoch"] if best else None,
        "best_val_macro_f1": best["val_macro_f1"] if best else None,
        "best_val_accuracy": best["val_accuracy"] if best else None,
        "minutes_this_run": round((time.time() - t_start) / 60, 1),
        "limit_used": args.limit,
        "files": [out["best_model"], out["last_checkpoint"], out["result_dir"] + "/history.json",
                  out["result_dir"] + "/plots/training_history.png"],
    }
    save_json(summary_path, summary)
    log.info("-" * 60)
    if best:
        log.info(f"Best epoch {best['epoch']}: val macro-F1 {best['val_macro_f1']:.4f}, "
                 f"accuracy {best['val_accuracy']:.4f}")
    log.info(f"Best model: {project_path(out['best_model'])}")