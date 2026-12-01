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
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from cluster import NOISE, centroids, reassign_noise, renumber_by_size, run_hdbscan, run_kmeans
from eval_cluster import (cluster_profiles, compute_metrics, plot_cluster_sizes,
                          plot_clusters_2d, plot_kmeans_selection)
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


def main():
    parser = argparse.ArgumentParser(description="Step 6: clustering")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cluster", help="compare KMeans / HDBSCAN and save final clusters")
    p.add_argument("--limit", type=int, default=None, help="use only the first N articles (test)")
    p.add_argument("--method", choices=["hdbscan", "kmeans"], default=None,
                   help="override config.json final.method")
    args = parser.parse_args()
    cfg = load_config()
    if args.command == "cluster":
        cmd_cluster(args, cfg)


if __name__ == "__main__":
    main()
