"""
main.py - Entry point of the Clustering module (Step 6).

What it does:
  1. loads the 10D UMAP vectors from Step 5
  2. tries KMeans (centroid-based) for several k
  3. tries HDBSCAN (density-based) for several min_cluster_size values
  4. compares all of them with Silhouette / Davies-Bouldin / Calinski-Harabasz
  5. builds the final clustering (config.json -> "final"), handles noise
  6. saves cluster_data.csv, cluster_info.json, metrics.csv, charts, summary.json

How to run (from the News-Classification folder, venv active):
    python Clustering/main.py cluster --limit 5000     # quick test
    python Clustering/main.py cluster                  # all articles
    python Clustering/main.py cluster --method kmeans  # final = KMeans instead
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from cluster import NOISE, centroids, reassign_noise, renumber_by_size, run_hdbscan, run_kmeans
from eval_cluster import (cluster_profiles, compute_metrics, plot_category_sizes,
                          plot_cluster_sizes, plot_clusters_2d, plot_kmeans_selection)
from label_cluster import (LLMError, apply_mapping, check_categories, from_mapping_file,
                           label_clusters, make_categories, to_mapping_file)
from utils import (load_config, project_path, save_json, set_seed, setup_logger,
                   to_builtin, update_summary_json)

CSV_COLUMNS = ["id", "title", "source", "origin", "time", "author", "section", "summary",
               "embedding_row"]


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_data(cfg, limit, log):
    X = np.load(project_path(cfg["input"]["umap_cluster_path"]))
    xy = np.load(project_path(cfg["input"]["umap_2d_path"]))
    df = pd.read_csv(project_path(cfg["input"]["processed_csv"]), usecols=CSV_COLUMNS)
    # make sure row i of the CSV is row i of the vectors
    X, xy = X[df["embedding_row"].values], xy[df["embedding_row"].values]
    total = len(df)
    if limit:
        df, X, xy = df.iloc[:limit].reset_index(drop=True), X[:limit], xy[:limit]
    log.info(f"Loaded {len(df):,} articles | vectors {X.shape}")
    return df, X, xy, total


def try_candidates(X, cfg, scale, log):
    """Run every KMeans k and every HDBSCAN size, return metric rows + labels."""
    seed, sample = cfg["random_seed"], cfg["metrics"]["silhouette_sample_size"]
    rows, labels_by_key = [], {}

    for k in cfg["kmeans"]["k_values"]:
        if k >= len(X):
            continue
        t = time.time()
        labels, _ = run_kmeans(X, k, seed, cfg["kmeans"]["n_init"])
        m = compute_metrics(X, labels, sample, seed)
        row = {"method": "kmeans", "k_or_min_size": k, **m,
               "silhouette_all_points": m["silhouette"], "seconds": round(time.time() - t, 1)}
        rows.append(row)
        labels_by_key[("kmeans", k)] = labels
        log.info(f"KMeans  k={k:<4} silhouette={m['silhouette']:.3f}  DB={m['davies_bouldin']:.3f}  "
                 f"CH={m['calinski_harabasz']:,.0f}  ({row['seconds']}s)")

    h = cfg["hdbscan"]
    for size in h["min_cluster_size_values"]:
        size_used = max(10, int(size * scale))
        t = time.time()
        labels, prob = run_hdbscan(X, size_used, h["min_samples"], h["cluster_selection_method"])
        m = compute_metrics(X, labels, sample, seed)
        sil_all = None
        if m["n_clusters"] >= 2:                     # fair comparison with KMeans:
            full, _, _ = reassign_noise(X, labels, cfg["noise"]["n_neighbors"])
            sil_all = compute_metrics(X, full, sample, seed)["silhouette"]
        row = {"method": "hdbscan", "k_or_min_size": size_used, **m,
               "silhouette_all_points": sil_all, "seconds": round(time.time() - t, 1)}
        rows.append(row)
        labels_by_key[("hdbscan", size_used)] = (labels, prob)
        log.info(f"HDBSCAN min_size={size_used:<4} clusters={m['n_clusters']:<3} noise={m['noise_pct']:.1f}%  "
                 f"silhouette(core)={m['silhouette'] or 0:.3f}  silhouette(all)={sil_all or 0:.3f}  "
                 f"({row['seconds']}s)")
    return rows, labels_by_key


def choose_final(X, cfg, method, rows, labels_by_key, scale, log):
    """Build the final labels. Returns labels, was_noise, confidence, info dict."""
    seed = cfg["random_seed"]
    fin = cfg["final"]
    if method == "kmeans":
        km_rows = [r for r in rows if r["method"] == "kmeans"]
        k = fin["kmeans_k"] or max(km_rows, key=lambda r: r["silhouette"])["k_or_min_size"]
        labels = labels_by_key.get(("kmeans", k))
        if labels is None:
            labels, _ = run_kmeans(X, k, seed, cfg["kmeans"]["n_init"])
        labels = renumber_by_size(labels)
        return labels, np.zeros(len(X), bool), np.ones(len(X)), {"method": "kmeans", "k": k}

    size = max(10, int(fin["hdbscan_min_cluster_size"] * scale))
    if ("hdbscan", size) in labels_by_key:
        raw, prob = labels_by_key[("hdbscan", size)]
    else:
        h = cfg["hdbscan"]
        raw, prob = run_hdbscan(X, size, h["min_samples"], h["cluster_selection_method"])
    labels, was_noise, conf = reassign_noise(X, raw, cfg["noise"]["n_neighbors"])
    labels, raw = renumber_by_size(labels, also=raw)     # numbering by final size
    conf[~was_noise] = prob[~was_noise]               # core points: HDBSCAN strength
    log.info(f"Noise handling: {was_noise.sum():,} noise articles given the cluster of their "
             f"{cfg['noise']['n_neighbors']} nearest neighbours")
    return labels, was_noise, conf, {"method": "hdbscan", "min_cluster_size": size, "raw_labels": raw}


def cmd_cluster(args, cfg):
    out = cfg["output"]
    log = setup_logger(project_path(out["log_path"]))
    set_seed(cfg["random_seed"])
    started, t0 = now_iso(), time.time()

    df, X, xy, total = load_data(cfg, args.limit, log)
    scale = len(X) / total                            # smaller test run -> smaller min_cluster_size
    method = args.method or cfg["final"]["method"]

    # 1) compare candidates
    rows, labels_by_key = try_candidates(X, cfg, scale, log)
    metrics_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(project_path(out["metrics_csv"])), exist_ok=True)
    metrics_df.to_csv(project_path(out["metrics_csv"]), index=False)

    # 2) final clustering + noise handling
    labels, was_noise, conf, info = choose_final(X, cfg, method, rows, labels_by_key, scale, log)
    seed, sample = cfg["random_seed"], cfg["metrics"]["silhouette_sample_size"]
    final_core = compute_metrics(X, info["raw_labels"], sample, seed) if method == "hdbscan" else None
    final_all = compute_metrics(X, labels, sample, seed)

    # 3) cluster profiles (input for Step 7 labelling)
    centres = centroids(X, labels)
    profiles = cluster_profiles(df, X, labels, was_noise, centres, cfg["profile"])

    # 4) save data
    result = df.copy()
    result["cluster_id"] = labels
    result["was_noise"] = was_noise
    result["cluster_confidence"] = np.round(conf, 3)
    result["umap_x"], result["umap_y"] = xy[:, 0].round(4), xy[:, 1].round(4)
    result.to_csv(project_path(out["cluster_csv"]), index=False, encoding="utf-8")
    save_json(project_path(out["cluster_info"]), to_builtin(profiles))

    # 5) charts
    pdir = project_path(out["plots_dir"])
    os.makedirs(pdir, exist_ok=True)
    km_rows = [r for r in rows if r["method"] == "kmeans"]
    plots = {
        "kmeans_k_selection": plot_kmeans_selection(km_rows, os.path.join(pdir, "kmeans_k_selection.png")),
        "clusters_2d": plot_clusters_2d(xy, labels, profiles, os.path.join(pdir, "clusters_2d.png")),
        "cluster_sizes": plot_cluster_sizes(profiles, os.path.join(pdir, "cluster_sizes.png")),
    }
    if not all(plots.values()):
        log.warning("Charts skipped: install matplotlib  (pip install matplotlib)")

    # 6) summary.json
    sizes = np.array([p["size"] for p in profiles])
    best_km = max(km_rows, key=lambda r: r["silhouette"]) if km_rows else None
    summary = {
        "created_at": now_iso(), "started_at": started,
        "minutes_total": round((time.time() - t0) / 60, 1),
        "input": cfg["input"]["umap_cluster_path"] + " (UMAP 10D of MiniLM embeddings)",
        "articles": len(df),
        "algorithms_compared": {
            "centroid_based": "KMeans, k = " + ", ".join(map(str, cfg["kmeans"]["k_values"])),
            "density_based": "HDBSCAN, min_cluster_size = "
                             + ", ".join(map(str, cfg["hdbscan"]["min_cluster_size_values"]))
                             + f", min_samples = {cfg['hdbscan']['min_samples']}",
        },
        "candidates": rows,
        "best_kmeans": {"k": best_km["k_or_min_size"], "silhouette": best_km["silhouette"],
                        "davies_bouldin": best_km["davies_bouldin"]} if best_km else None,
        "final_method": {k: v for k, v in info.items() if k != "raw_labels"},
        "why_final_method": (
            "HDBSCAN finds topics of any shape and size without fixing k, and separates "
            "articles that fit no topic (noise) instead of forcing them into a cluster. "
            "On its core points it scores a higher silhouette than every KMeans run, and its "
            "clusters are more topic-pure. KMeans gets a higher silhouette only when HDBSCAN's "
            "noise is counted after reassignment, because noise points sit between topics."
        ) if method == "hdbscan" else "KMeans chosen in config / command line.",
        "noise_handling": (
            f"{int(was_noise.sum()):,} noise articles ({100 * was_noise.mean():.1f}%) were not "
            f"dropped and no 'Other' class was made. Each one got the cluster that most of its "
            f"{cfg['noise']['n_neighbors']} nearest clustered neighbours belong to "
            "(k-nearest-neighbour vote). Column was_noise marks them and cluster_confidence "
            "holds the vote share, so they can be filtered later."
        ) if method == "hdbscan" else "KMeans has no noise: every article is in a cluster.",
        "final_metrics_core_points": final_core,
        "final_metrics_all_points": final_all,
        "cluster_sizes": {"n_clusters": len(profiles), "min": int(sizes.min()),
                          "max": int(sizes.max()), "median": int(np.median(sizes))},
        "clusters": [{"cluster_id": p["cluster_id"], "size": p["size"],
                      "top_words": p["top_words"][:6],
                      "examples": p["representative_titles"][:3]} for p in profiles],
        "output_files": [out["cluster_csv"], out["cluster_info"], out["metrics_csv"],
                         out["plots_dir"] + "/*.png"],
        "random_seed": cfg["random_seed"],
    }
    update_summary_json(project_path(out["summary_path"]), "clustering", to_builtin(summary))

    # 7) screen report
    log.info("-" * 60)
    log.info(f"Final: {method.upper()} | clusters: {len(profiles)} | noise reassigned: "
             f"{int(was_noise.sum()):,} ({100 * was_noise.mean():.1f}%) | "
             f"sizes {sizes.min()}-{sizes.max()} | {summary['minutes_total']} min")
    if final_core:
        log.info(f"Core points : silhouette={final_core['silhouette']}  DB={final_core['davies_bouldin']}")
    log.info(f"All points  : silhouette={final_all['silhouette']}  DB={final_all['davies_bouldin']}")
    for p in profiles[:10]:
        log.info(f"  #{p['cluster_id']:<3} {p['size']:>5}  {', '.join(p['top_words'][:5])}")
    log.info(f"Saved: {project_path(out['cluster_csv'])}")

# ----------------------------------------------------------------------
# Step 7: label
# ----------------------------------------------------------------------

def cmd_label(args, cfg):
    """A + B: name every cluster, then draft the categories (mapping file to review)."""
    out, lcfg = cfg["output"], cfg["labeling"]
    log = setup_logger(project_path("Cluster_Data/labeling.log"))
    load_dotenv(project_path(".env"))
    api_key = os.getenv(lcfg["api_key_env"])
    if not api_key:
        log.error(f"{lcfg['api_key_env']} not found in .env")
        return
    with open(project_path(out["cluster_info"]), "r", encoding="utf-8") as f:
        profiles = json.load(f)
    stats = {"calls": 0, "tokens_in": 0, "tokens_out": 0}
    t0 = time.time()
    log.info(f"Model: {lcfg['model']} | clusters: {len(profiles)}")

    try:
        labels = label_clusters(profiles, lcfg, api_key, project_path(lcfg["labels_path"]),
                                log, stats, relabel=args.relabel)
        log.info(f"All {len(labels)} clusters labelled. Grouping into "
                 f"{lcfg['min_categories']}-{lcfg['max_categories']} categories ...")
        categories, problems = make_categories(labels, lcfg, api_key, log, stats)
    except LLMError as e:
        log.error(f"LLM error: {e}")
        return

    save_json(project_path(lcfg["mapping_path"]), to_mapping_file(categories, labels))
    by_id = {x["cluster_id"]: x for x in labels}
    log.info("-" * 60)
    for c in sorted(categories, key=lambda c: -sum(by_id[i]["size"] for i in c["cluster_ids"] if i in by_id)):
        size = sum(by_id[i]["size"] for i in c["cluster_ids"] if i in by_id)
        names = ", ".join(by_id[i]["label"] for i in c["cluster_ids"] if i in by_id)
        log.info(f"{c['name']:<22} {size:>6,}  <- {names}")
    log.info("-" * 60)
    log.info(f"LLM calls: {stats['calls']} | tokens in/out: {stats['tokens_in']:,}/{stats['tokens_out']:,} "
             f"| {time.time() - t0:.0f}s")
    if problems:
        log.warning(f"Still breaks rules, fix by hand: {problems}")
    log.info(f"Review this file, then run 'apply': {project_path(lcfg['mapping_path'])}")
    with open(project_path("Cluster_Data/labeling_stats.json"), "w", encoding="utf-8") as f:
        json.dump({**stats, "model": lcfg["model"], "finished_at": now_iso()}, f, indent=2)


# ----------------------------------------------------------------------
# Step 7: apply
# ----------------------------------------------------------------------

def cmd_apply(args, cfg):
    """D: read the reviewed mapping file and give every article its category."""
    out, lcfg = cfg["output"], cfg["labeling"]
    log = setup_logger(project_path("Cluster_Data/labeling.log"))
    with open(project_path(lcfg["labels_path"]), "r", encoding="utf-8") as f:
        labels = json.load(f)
    with open(project_path(lcfg["mapping_path"]), "r", encoding="utf-8") as f:
        categories = from_mapping_file(json.load(f))

    problems = check_categories(categories, [x["cluster_id"] for x in labels],
                                lcfg["min_categories"], lcfg["max_categories"])
    if problems:
        for p in problems:
            log.error(f"Mapping file problem: {p}")
        log.error("Fix category_mapping.json and run apply again.")
        return

    df = pd.read_csv(project_path(out["cluster_csv"]))
    df = df.drop(columns=[c for c in ("cluster_label", "category", "category_id") if c in df])
    df, order = apply_mapping(df, labels, categories)
    df.to_csv(project_path(out["cluster_csv"]), index=False, encoding="utf-8")

    # categories.json: id -> name, used later by the classifier (Step 8)
    counts = df["category"].value_counts()
    desc = {c["name"]: c["description"] for c in categories}
    by_id = {x["cluster_id"]: x for x in labels}
    cat_info = []
    for i, name in enumerate(order):
        sub = df[df["category"] == name]
        core = sub[~sub["was_noise"]]
        cat_info.append({
            "category_id": i, "name": name, "description": desc.get(name, ""),
            "size": int(counts[name]), "pct": round(100 * counts[name] / len(df), 2),
            "clusters": [f"{cid}: {by_id[cid]['label']}" for cid in sorted(sub["cluster_id"].unique())],
            "sample_titles": core.sample(min(lcfg["samples_per_category"], len(core)),
                                         random_state=cfg["random_seed"])["title"].tolist(),
        })
    save_json(project_path(lcfg["categories_path"]), cat_info)
    plot_category_sizes(counts, os.path.join(project_path(out["plots_dir"]), "category_sizes.png"))

    stats = {}
    stats_path = project_path("Cluster_Data/labeling_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
    update_summary_json(project_path(out["summary_path"]), "labeling", to_builtin({
        "created_at": now_iso(),
        "model": lcfg["model"] + " (open-source, via OpenRouter API)",
        "method": ("A: the LLM named each cluster from its top words, main sources and "
                   f"{lcfg['titles_per_cluster']} most typical headlines. "
                   "B: the LLM grouped the cluster labels into "
                   f"{lcfg['min_categories']}-{lcfg['max_categories']} categories with rules "
                   "(every cluster in exactly one category, no catch-all 'Other' class); "
                   "broken rules were sent back to the LLM to fix. "
                   "C: the mapping was reviewed by hand before applying."),
        "llm_usage": stats,
        "n_clusters": len(labels), "n_categories": len(order),
        "categories": [{k: c[k] for k in ("category_id", "name", "size", "pct", "clusters")}
                       for c in cat_info],
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "cluster_labels": [{k: x[k] for k in ("cluster_id", "label", "size")} for x in labels],
        "output_files": [out["cluster_csv"] + " (cluster_label, category, category_id)",
                         lcfg["labels_path"], lcfg["mapping_path"], lcfg["categories_path"],
                         out["plots_dir"] + "/category_sizes.png"],
    }))

    log.info("-" * 60)
    for c in cat_info:
        log.info(f"{c['category_id']:>2}  {c['name']:<22} {c['size']:>6,}  ({c['pct']}%)")
    log.info(f"Categories: {len(order)} | biggest/smallest = {counts.max() / counts.min():.1f}x")
    log.info(f"Saved: {project_path(out['cluster_csv'])}")


def main():
    parser = argparse.ArgumentParser(description="Step 6: clustering")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cluster", help="compare KMeans / HDBSCAN and save final clusters")
    p.add_argument("--limit", type=int, default=None, help="use only the first N articles (test)")
    p.add_argument("--method", choices=["hdbscan", "kmeans"], default=None,
                   help="override config.json final.method")
    p = sub.add_parser("label", help="Step 7: LLM names clusters + drafts categories")
    p.add_argument("--relabel", action="store_true", help="ignore saved cluster labels, ask again")
    sub.add_parser("apply", help="Step 7: apply the reviewed category_mapping.json")
    args = parser.parse_args()
    cfg = load_config()
    if args.command == "cluster":
        cmd_cluster(args, cfg)
    elif args.command == "label":
        cmd_label(args, cfg)
    elif args.command == "apply":
        cmd_apply(args, cfg)


if __name__ == "__main__":
    main()
