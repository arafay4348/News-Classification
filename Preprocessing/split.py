"""
split.py - Step 8a: make the train / validation / test sets for the classifier.

Input : Cluster_Data/cluster_data.csv   (every article has a category from Step 7)
Output: Train-Test_Data/train.csv, val.csv, test.csv, label_map.json, summary.json

What it does:
  1. text = title + ". " + summary          (what the classifier will read)
  2. drops articles whose title appears twice (same story from two sources), so the
     same story cannot be in train AND test (that would make the test score too good)
  3. stratified split 80 / 10 / 10: every category keeps the same share in each set
  4. TRAIN only: drops articles with a very small margin (they sat between two
     clusters in Step 6, so their label is the least certain). Val and test keep
     everything, so their scores stay honest. Set MIN_TRAIN_MARGIN = 0 to turn off.
  5. class weights from the TRAIN set only (used by the loss to handle imbalance)

Run (from the News-Classification folder):
    python Preprocessing/split.py
"""

import json
import os
import re
from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV = "Cluster_Data/cluster_data.csv"
OUTPUT_DIR = "Train-Test_Data"
VAL_SHARE, TEST_SHARE = 0.10, 0.10
SEED = 42
MIN_TRAIN_MARGIN = 0.0      # 0 = off (unsure labels were fixed by relabel.py)
KEEP = ["id", "text", "label", "category", "cluster_id", "margin", "source", "title"]


def p(rel):
    return os.path.join(PROJECT_DIR, rel)


def title_key(t):
    """lower case, letters and digits only -> same story with tiny differences matches"""
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


def main():
    df = pd.read_csv(p(INPUT_CSV))
    n_start = len(df)

    df["title"] = df["title"].fillna("").str.strip()
    df["summary"] = df["summary"].fillna("").str.strip()
    df["text"] = (df["title"].str.rstrip(".") + ". " + df["summary"]).str.strip()
    df["label"] = df["category_id"].astype(int)

    df = df[df["text"].str.len() > 20]
    df["_key"] = df["title"].map(title_key)
    dupes = int(df["_key"].duplicated().sum())
    df = df.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)

    # 80 / 10 / 10, stratified by label
    train, rest = train_test_split(df, test_size=VAL_SHARE + TEST_SHARE,
                                   stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=TEST_SHARE / (VAL_SHARE + TEST_SHARE),
                                 stratify=rest["label"], random_state=SEED)

    # remove the least certain labels from train only
    before = train["label"].value_counts()
    weak = (train["margin"] < MIN_TRAIN_MARGIN) if MIN_TRAIN_MARGIN > 0 else (train["margin"] != train["margin"])
    train = train[~weak]
    removed = (before - train["label"].value_counts()).fillna(0).astype(int)

    os.makedirs(p(OUTPUT_DIR), exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[KEEP].to_csv(p(f"{OUTPUT_DIR}/{name}.csv"), index=False, encoding="utf-8")

    # label map: id -> category name (the classifier's output order)
    label_map = (df[["label", "category"]].drop_duplicates().sort_values("label")
                 .set_index("label")["category"].to_dict())
    label_map = {int(k): v for k, v in label_map.items()}
    with open(p(f"{OUTPUT_DIR}/label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    # class weights from train only: rare class -> bigger weight (mean weight = 1)
    counts = train["label"].value_counts().sort_index()
    weights = (len(train) / (len(counts) * counts)).round(4)

    per_class = {}
    for lid, name in label_map.items():
        per_class[name] = {"label": lid,
                           "train": int((train["label"] == lid).sum()),
                           "train_removed_low_margin": int(removed.get(lid, 0)),
                           "val": int((val["label"] == lid).sum()),
                           "test": int((test["label"] == lid).sum()),
                           "class_weight": float(weights[lid])}
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": INPUT_CSV,
        "articles_in": n_start,
        "duplicate_titles_removed": dupes,
        "articles_used": len(df),
        "text": "title + '. ' + summary (LLM summary from Step 3)",
        "split": {"method": "stratified by category", "seed": SEED,
                  "train": len(train), "val": len(val), "test": len(test),
                  "shares": "80 / 10 / 10"},
        "n_classes": len(label_map),
        "train_label_filter": {
            "rule": (f"train articles with margin < {MIN_TRAIN_MARGIN} removed (label least "
                     "certain: the article sat between two clusters in Step 6)")
                    if MIN_TRAIN_MARGIN > 0 else "off: unsure labels were fixed one by one "
                    "by the LLM in Clustering/relabel.py",
            "removed": int(weak.sum()), "val_and_test": "not filtered (honest scores)"},
        "imbalance_handling": "class weights in the loss, computed from the train set only; "
                              "val and test keep the real class shares",
        "text_length_words": {"mean": round(df["text"].str.split().str.len().mean(), 1),
                              "max": int(df["text"].str.split().str.len().max())},
        "per_class": per_class,
        "files": [f"{OUTPUT_DIR}/{x}" for x in
                  ("train.csv", "val.csv", "test.csv", "label_map.json")],
    }
    with open(p(f"{OUTPUT_DIR}/summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Articles: {n_start:,} -> {len(df):,} (removed {dupes:,} duplicate titles)")
    print(f"Train: removed {int(weak.sum()):,} low-margin articles" +
          (f" (margin < {MIN_TRAIN_MARGIN})" if MIN_TRAIN_MARGIN > 0 else " (filter off)"))
    print(f"train {len(train):,} | val {len(val):,} | test {len(test):,}")
    for name, c in per_class.items():
        print(f"  {c['label']:>2} {name:<20} train {c['train']:>5,} (-{c['train_removed_low_margin']:,})"
              f"  val {c['val']:>4,}  test {c['test']:>4,}  weight {c['class_weight']}")
    print(f"Saved to {p(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()