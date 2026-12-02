"""
utils.py - Small helpers shared by the Clustering module.
(config loading, paths, logger, summary.json, seed)
"""

import json
import logging
import os
import random
from datetime import datetime, timezone

import numpy as np

CLUSTER_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CLUSTER_DIR)


def project_path(p):
    """Turn a path from config.json (relative to the project folder) into a full path."""
    return os.path.join(PROJECT_DIR, p)


def load_config():
    with open(os.path.join(CLUSTER_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def set_seed(seed):
    """Same seed -> same clusters on every run (reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)


def setup_logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger = logging.getLogger("clustering")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def update_summary_json(path, section, data):
    """summary.json can hold several sections: update only our own."""
    summary = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary[section] = data
    save_json(path, summary)


def to_builtin(x):
    """numpy numbers -> normal Python numbers (json cannot save numpy types)."""
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    return x
