"""
relabel.py - Step 7b: give the hardest articles their OWN label with an LLM.

Why: in Step 7 every article got the label of its whole cluster. Two clusters were
grouped by COUNTRY, not by topic (Pakistan, UAE), so e.g. Pakistan cricket news was
labelled "Politics". Articles with a very small margin (between two clusters) also have
unsure labels. Here each of those articles is read by the LLM one by one and put into
the category that fits its own topic.

Which articles:  cluster in GEO_CLUSTERS  OR  margin < MIN_MARGIN   (~12,000)
Model:           same open-source LLM as Step 7 (Clustering/config.json "labeling")
Also:            "Middle East" is renamed "World Affairs" (without the UAE cluster it
                 holds world conflicts and diplomacy, not one region)

Run (from the News-Classification folder):
    python Clustering/relabel.py --limit 50      # test: 50 articles, shows the changes
    python Clustering/relabel.py                 # all (~10-15 minutes, about $0.5)
    python Clustering/relabel.py --apply         # write the new labels into cluster_data.csv

Progress is saved after every article (Cluster_Data/relabel_progress.csv), so a stop
or crash never pays twice: run the same command again and it continues.
"""

import argparse
import csv
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from label_cluster import LLMError, call_llm, extract_json
from utils import load_config, project_path, save_json, setup_logger, update_summary_json

GEO_CLUSTERS = {13: "Pakistan Politics", 14: "UAE News"}
MIN_MARGIN = 0.02
WORKERS = 16
MAX_SUMMARY_WORDS = 120
RENAME = {"Middle East": "World Affairs"}

CATEGORIES = {
    "Politics": "governments, elections, parliaments, courts and political parties, in any country",
    "Gadgets & Deals": "consumer devices, product reviews, prices and shopping deals",
    "Technology & AI": "artificial intelligence, tech companies' products and platforms, social media, data, cyber security",
    "World Affairs": "wars, military action, diplomacy and relations between countries",
    "Entertainment": "film, TV, music, video games, celebrities, books, arts and culture",
    "Economy": "cost of living, prices, inflation, energy bills, jobs, budgets, the wider economy",
    "Health": "medicine, diseases, health research, hospitals and wellbeing",
    "Science": "scientific discoveries in space, physics, earth science, biology and nature",
    "Business & Markets": "companies, CEOs, deals, stock markets, investment and trade",
    "Crime & Violence": "crimes, police cases, attacks, accidents and deaths",
    "Sports": "matches, tournaments, teams, players and athletes in any sport",
}

PROGRESS = "Cluster_Data/relabel_progress.csv"
CLUSTER_CSV = "Cluster_Data/cluster_data.csv"

SYSTEM = "You are a news editor who files each article under one category. Reply with JSON only."


def build_prompt(title, summary):
    cats = "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES.items())
    words = str(summary).split()
    summary = " ".join(words[:MAX_SUMMARY_WORDS])
    return (
        f"Categories:\n{cats}\n\n"
        f"Article title: {title}\n"
        f"Article summary: {summary}\n\n"
        "Choose the ONE category that best fits the main topic of this article. "
        "Judge by what the article is about, not by which country it mentions.\n"
        'Reply with JSON only: {"category": "<exact category name>"}'
    )


def match_category(text):
    """Accept small differences in case or spaces; None if it is not one of ours."""
    t = str(text).strip().lower()
    for name in CATEGORIES:
        if t == name.lower():
            return name
    for name in CATEGORIES:                     # e.g. "Sports news" -> Sports
        if name.lower() in t:
            return name
    return None


def classify(row, lcfg, api_key, log, stats, lock):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(row["title"], row["summary"])}]
    for attempt in range(3):
        text, tin, tout = call_llm(messages, lcfg, api_key, log)
        with lock:
            stats["calls"] += 1
            stats["tokens_in"] += tin
            stats["tokens_out"] += tout
        try:
            name = match_category(extract_json(text).get("category", ""))
        except (ValueError, json.JSONDecodeError):
            name = None
        if name:
            return name
    return None                                  # keep the old label


def load_progress():
    path = project_path(PROGRESS)
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype={"id": str})
    return dict(zip(df["id"], df["new_category"]))


def run_llm(args, cfg, log):
    lcfg = dict(cfg["labeling"])
    lcfg["max_output_tokens"] = 30
    load_dotenv(project_path(".env"))
    api_key = os.getenv(lcfg["api_key_env"])
    if not api_key:
        log.error(f"{lcfg['api_key_env']} not found in .env")
        return

    df = pd.read_csv(project_path(CLUSTER_CSV), dtype={"id": str})
    old_cat = df["category_cluster"] if "category_cluster" in df else df["category"]
    df["old_category"] = old_cat.replace(RENAME)
    chosen = df[df["cluster_id"].isin(GEO_CLUSTERS) | (df["margin"] < MIN_MARGIN)]
    done = load_progress()
    todo = chosen[~chosen["id"].isin(done)]
    if args.limit:
        todo = todo.sample(n=min(args.limit, len(todo)), random_state=42)
    log.info(f"Model {lcfg['model']} | selected {len(chosen):,} articles "
             f"(geo clusters {int(chosen['cluster_id'].isin(GEO_CLUSTERS).sum()):,}, "
             f"low margin {int((chosen['margin'] < MIN_MARGIN).sum()):,}) | "
             f"already done {len(done):,} | to do now {len(todo):,}")

    path = project_path(PROGRESS)
    new_file = not os.path.exists(path)
    stats = {"calls": 0, "tokens_in": 0, "tokens_out": 0}
    lock = threading.Lock()
    t0, n_done, n_changed, n_failed = time.time(), 0, 0, 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "old_category", "new_category"])
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(classify, row, lcfg, api_key, log, stats, lock): row
                       for _, row in todo.iterrows()}
            try:
                for fut in as_completed(futures):
                    row = futures[fut]
                    try:
                        new = fut.result()
                    except LLMError as e:
                        log.error(f"LLM error, stopping: {e}")
                        pool.shutdown(cancel_futures=True)
                        break
                    if new is None:
                        n_failed += 1
                        continue
                    with lock:
                        writer.writerow([row["id"], row["old_category"], new])
                        f.flush()
                    n_done += 1
                    n_changed += new != row["old_category"]
                    if args.limit and new != row["old_category"]:
                        log.info(f"  {row['old_category']:<18} -> {new:<18} | {str(row['title'])[:70]}")
                    if n_done % 500 == 0:
                        rate = n_done / (time.time() - t0)
                        log.info(f"{n_done:,}/{len(todo):,} done | changed {n_changed:,} | "
                                 f"{rate:.1f}/s | ETA {(len(todo) - n_done) / rate / 60:.0f} min")
            except KeyboardInterrupt:
                log.info("Stopped. Run the same command again to continue.")
                pool.shutdown(cancel_futures=True)

    log.info("-" * 60)
    log.info(f"This run: {n_done:,} labelled | changed {n_changed:,} "
             f"({100 * n_changed / max(n_done, 1):.1f}%) | failed {n_failed} | "
             f"{(time.time() - t0) / 60:.1f} min | tokens in/out "
             f"{stats['tokens_in']:,}/{stats['tokens_out']:,}")
    total_done = len(load_progress())
    log.info(f"Progress: {total_done:,}/{len(chosen):,} selected articles have a new label")
    if total_done >= len(chosen):
        log.info("All done. Next:  python Clustering/relabel.py --apply")
    stats_path = project_path("Cluster_Data/relabel_stats.json")
    old = json.load(open(stats_path, encoding="utf-8")) if os.path.exists(stats_path) else {}
    save_json(stats_path, {k: old.get(k, 0) + stats[k] for k in stats} | {"model": lcfg["model"]})


def apply(cfg, log):
    path = project_path(CLUSTER_CSV)
    df = pd.read_csv(path, dtype={"id": str})
    if "category_cluster" not in df:                 # first apply: keep the Step 7 label
        df["category_cluster"] = df["category"]
        shutil.copy(path, path + ".bak")
    df["category_cluster"] = df["category_cluster"].replace(RENAME)
    new = load_progress()
    df["category"] = [new.get(i, c) for i, c in zip(df["id"], df["category_cluster"])]
    df["label_source"] = ["llm_article" if i in new else "cluster" for i in df["id"]]

    order = df["category"].value_counts().index.tolist()
    df["category_id"] = df["category"].map({n: i for i, n in enumerate(order)})
    df.to_csv(path, index=False, encoding="utf-8")

    by_llm = df[df["label_source"] == "llm_article"]
    changed = by_llm[by_llm["category"] != by_llm["category_cluster"]]
    moves = (changed.groupby(["category_cluster", "category"]).size()
             .sort_values(ascending=False).head(12))
    counts = df["category"].value_counts()
    before = df["category_cluster"].value_counts()

    cats = [{"category_id": i, "name": n, "description": CATEGORIES.get(n, ""),
             "size": int(counts[n]), "pct": round(100 * counts[n] / len(df), 2)}
            for i, n in enumerate(order)]
    save_json(project_path("Cluster_Data/categories.json"), cats)
    stats_path = project_path("Cluster_Data/relabel_stats.json")
    stats = json.load(open(stats_path, encoding="utf-8")) if os.path.exists(stats_path) else {}
    update_summary_json(project_path("Cluster_Data/summary.json"), "relabeling", {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "why": "Cluster-level labels were wrong for clusters grouped by country (Pakistan, UAE) "
               "and unsure for articles between two clusters. Those articles were labelled "
               "one by one by the LLM, by topic.",
        "selected": {"geo_clusters": {str(k): v for k, v in GEO_CLUSTERS.items()},
                     "low_margin_below": MIN_MARGIN},
        "model": stats.get("model"), "llm_usage": stats,
        "renamed": RENAME,
        "articles_relabelled": len(by_llm),
        "labels_changed": len(changed),
        "pct_changed": round(100 * len(changed) / max(len(by_llm), 1), 2),
        "top_moves": [{"from": a, "to": b, "count": int(c)} for (a, b), c in moves.items()],
        "category_sizes_before": {k: int(v) for k, v in before.items()},
        "category_sizes_after": {k: int(v) for k, v in counts.items()},
        "columns": "category = final label (used for training); category_cluster = Step 7 "
                   "label; label_source = cluster | llm_article",
    })

    log.info("-" * 60)
    log.info(f"Relabelled {len(by_llm):,} articles | changed {len(changed):,} "
             f"({100 * len(changed) / max(len(by_llm), 1):.1f}%)")
    log.info("Biggest moves:")
    for (a, b), c in moves.items():
        log.info(f"  {a:<20} -> {b:<20} {c:>5,}")
    log.info("Category sizes (before -> after):")
    for n in order:
        log.info(f"  {counts.index.get_loc(n):>2}  {n:<20} {int(before.get(n, 0)):>6,} -> {int(counts[n]):>6,}")
    log.info(f"Biggest / smallest = {counts.max() / counts.min():.1f}x")
    log.info(f"Saved: {path}  (old file kept as cluster_data.csv.bak)")


def main():
    parser = argparse.ArgumentParser(description="Step 7b: per-article LLM relabelling")
    parser.add_argument("--limit", type=int, default=None, help="only N articles (test)")
    parser.add_argument("--apply", action="store_true", help="write the new labels into cluster_data.csv")
    args = parser.parse_args()
    cfg = load_config()
    log = setup_logger(project_path("Cluster_Data/relabel.log"))
    if args.apply:
        apply(cfg, log)
    else:
        run_llm(args, cfg, log)


if __name__ == "__main__":
    main()