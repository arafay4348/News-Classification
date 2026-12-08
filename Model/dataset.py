"""
dataset.py - Data loading for the classifier, plus small helpers (paths, config, logger, seed).

  load_split()     read train.csv / val.csv / test.csv
  NewsDataset      tokenizes every text ONCE at the start (fast on CPU)
  make_loader()    batches with dynamic padding: each batch is padded only to its own
                   longest text, not always to max_length -> less work
  get_device()     GPU (cuda, e.g. on Colab) if available, else CPU
"""

import json
import logging
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(MODEL_DIR)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def project_path(rel):
    return os.path.join(PROJECT_DIR, rel)


def load_config():
    with open(os.path.join(MODEL_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_label_map(cfg):
    with open(project_path(cfg["data"]["label_map"]), "r", encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def set_seed(seed):
    """Same seed -> same shuffling, same dropout, same starting head -> same result."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(cfg):
    """'auto' -> GPU (cuda) if there is one (Colab), else CPU."""
    want = cfg["training"].get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def setup_logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger = logging.getLogger("model")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------

def load_split(cfg, name, limit=None):
    """name = 'train' | 'val' | 'test'. limit -> first N rows (quick test)."""
    df = pd.read_csv(project_path(cfg["data"][f"{name}_csv"]))
    df = df.dropna(subset=[cfg["data"]["text_column"]]).reset_index(drop=True)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=cfg["training"]["seed"]).reset_index(drop=True)
    return df


class NewsDataset(Dataset):
    """Holds token ids for every article and its label."""

    def __init__(self, texts, labels, tokenizer, max_length):
        enc = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.input_ids = enc["input_ids"]
        self.labels = list(labels)
        # how many texts were cut at max_length (logged, so we know if 128 is enough)
        self.truncated = sum(1 for ids in self.input_ids if len(ids) >= max_length)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.input_ids[i], self.labels[i]


def make_collate(pad_id):
    def collate(batch):
        ids, labels = zip(*batch)
        longest = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), longest), pad_id, dtype=torch.long)
        attention = torch.zeros((len(ids), longest), dtype=torch.long)
        for row, x in enumerate(ids):
            input_ids[row, :len(x)] = torch.tensor(x, dtype=torch.long)
            attention[row, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": attention,
                "labels": torch.tensor(labels, dtype=torch.long)}
    return collate


def make_loader(dataset, batch_size, pad_id, shuffle, seed=0):
    """shuffle uses its own seeded generator, so a resumed run sees the same order."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      collate_fn=make_collate(pad_id), num_workers=0,
                      pin_memory=torch.cuda.is_available())