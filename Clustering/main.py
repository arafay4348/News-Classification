"""
main.py - Entry point of the Clustering module (Step 6).

Clustering runs directly on the 384D MiniLM embeddings (no dimension reduction).
UMAP 2D is used only to draw the picture.

What it does:
  1. loads embeddings.npy (58,079 x 384, normalized)
  2. tries KMeans (centroid-based) for several k
  3. tries HDBSCAN (density-based) on a sample, for comparison
  4. picks the final k: best silhouette among k <= max_k_for_final
  5. checks the final k with other random seeds (stability)
  6. saves cluster_data.csv, cluster_info.json, metrics.csv, charts, summary.json

How to run (from the News-Classification folder, venv active):
    python Clustering/main.py cluster --limit 5000     # quick test
    python Clustering/main.py cluster                  # all articles
    python Clustering/main.py cluster --k 11           # force a k

Step 7 (cluster labelling with an LLM):
    python Clustering/main.py label                    # name clusters + draft categories
    (review / edit Cluster_Data/category_mapping.json)
    python Clustering/main.py apply                    # give every article its category
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from cluster import (centroid_confidence, renumber_by_size, run_hdbscan, run_kmeans,
                     seed_stability)
from eval_cluster import (cluster_profiles, compute_metrics, plot_category_sizes,
                          plot_cluster_sizes, plot_clusters_2d, plot_kmeans_selection)
from label_cluster import (LLMError, apply_mapping, check_categories, from_mapping_file,
                           label_clusters, make_categories, to_mapping_file)
from utils import (load_config, now_iso, project_path, save_json, set_seed, setup_logger,
                   to_builtin, update_summary_json)

CSV_COLUMNS = ["id", "title", "source", "origin", "time", "author", "section", "summary",
               "embedding_row"]


def load_data(cfg, limit, log):
    E = np.load(project_path(cfg["input"]["embeddings_path"]))
    xy = np.load(project_path(cfg["input"]["umap_2d_path"]))
    df = pd.read_csv(project_path(cfg["input"]["processed_csv"]), usecols=CSV_COLUMNS)
    rows = df["embedding_row"].values                  # row i of the CSV = row i of the vectors
    E, xy = E[rows].astype(np.float32), xy[rows]
    E /= np.linalg.norm(E, axis=1, keepdims=True)      # make sure length = 1 (cosine)
    if limit:
        df, E, xy = df.iloc[:limit].reset_index(drop=True), E[:limit], xy[:limit]
    log.info(f"Loaded {len(df):,} articles | embeddings {E.shape} (no dimension reduction)")
    return df, E, xy


def try_kmeans(E, cfg, log):
    seed, mcfg = cfg["random_seed"], cfg["metrics"]
    rows, runs = [], {}
    for k in cfg["kmeans"]["k_values"]:
        if k >= len(E):
            continue
        t = time.time()
        labels, centres = run_kmeans(E, k, seed, cfg["kmeans"]["n_init"])
        m = compute_metrics(E, labels, mcfg["silhouette_sample_size"], seed, mcfg["silhouette_metric"])
        sizes = np.bincount(labels)
        row = {"method": "kmeans", "k": k, **m, "min_size": int(sizes.min()),
               "max_size": int(sizes.max()), "seconds": round(time.time() - t, 1)}
        rows.append(row)
        runs[k] = (labels, centres)
        log.info(f"KMeans k={k:<3} silhouette={m['silhouette']:.4f}  DB={m['davies_bouldin']:.3f}  "
                 f"CH={m['calinski_harabasz']:,.0f}  sizes {row['min_size']}-{row['max_size']}  "
                 f"({row['seconds']}s)")
    return rows, runs


def try_hdbscan(E, cfg, log):
    """Density-based comparison on a random sample (HDBSCAN is very slow in 384D)."""
    h = cfg["hdbscan"]
    if not h["enabled"]:
        return []
    seed, mcfg = cfg["random_seed"], cfg["metrics"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(E), min(h["sample_size"], len(E)), replace=False)
    rows = []
    for s in h["settings"]:
        t = time.time()
        labels = run_hdbscan(E[idx], s["min_cluster_size"], s["min_samples"])
        m = compute_metrics(E[idx], labels, mcfg["silhouette_sample_size"], seed, mcfg["silhouette_metric"])
        row = {"method": "hdbscan", "sample_size": len(idx), **s, **m,
               "seconds": round(time.time() - t, 1)}
        rows.append(row)
        log.info(f"HDBSCAN (sample {len(idx):,}) min_size={s['min_cluster_size']} "
                 f"min_samples={s['min_samples']}: clusters={m['n_clusters']} "
                 f"noise={m['noise_pct']:.1f}%  ({row['seconds']}s)")
    return rows


def choose_k(rows, cfg, forced_k):
    if forced_k:
        return forced_k, f"k={forced_k} given on the command line"
    kc = cfg["kmeans"]
    if kc["final_k"]:
        return kc["final_k"], f"k={kc['final_k']} set in config.json"
    allowed = [r for r in rows if r["k"] <= kc["max_k_for_final"]]
    best = max(allowed, key=lambda r: r["silhouette"])
    return best["k"], (f"highest silhouette among k <= {kc['max_k_for_final']} "
                       f"(the project wants at most {kc['max_k_for_final']} clusters)")


def cmd_cluster(args, cfg):
    out = cfg["output"]
    log = setup_logger(project_path(out["log_path"]))
    set_seed(cfg["random_seed"])
    started, t0 = now_iso(), time.time()
    seed, mcfg = cfg["random_seed"], cfg["metrics"]

    df, E, xy = load_data(cfg, args.limit, log)

    # 1) compare
    km_rows, runs = try_kmeans(E, cfg, log)
    hdb_rows = try_hdbscan(E, cfg, log)
    pd.DataFrame(km_rows + hdb_rows).to_csv(project_path(out["metrics_csv"]), index=False)

    # 2) final KMeans
    k, why_k = choose_k(km_rows, cfg, args.k)
    if k in runs:
        labels, centres = runs[k]
    else:
        labels, centres = run_kmeans(E, k, seed, cfg["kmeans"]["n_init"])
    labels, centres = renumber_by_size(labels, centres)
    similarity, margin = centroid_confidence(E, labels, centres)
    final = compute_metrics(E, labels, mcfg["silhouette_sample_size"], seed, mcfg["silhouette_metric"])
    log.info(f"Final k={k} ({why_k})")
    stab_mean, stab_all = seed_stability(E, k, labels, cfg["kmeans"]["stability_seeds"],
                                         cfg["kmeans"]["n_init"])
    log.info(f"Seed stability (Adjusted Rand Index vs seeds {cfg['kmeans']['stability_seeds']}): "
             f"{stab_mean:.3f}")

    # 3) profiles (input for Step 7)
    profiles = cluster_profiles(df, labels, similarity, cfg["profile"])

    # 4) save data
    result = df.copy()
    result["cluster_id"] = labels
    result["centroid_similarity"] = np.round(similarity, 4)
    result["margin"] = np.round(margin, 4)
    result["umap_x"], result["umap_y"] = xy[:, 0].round(4), xy[:, 1].round(4)
    result.to_csv(project_path(out["cluster_csv"]), index=False, encoding="utf-8")
    save_json(project_path(out["cluster_info"]), to_builtin(profiles))

    # 5) charts
    pdir = project_path(out["plots_dir"])
    os.makedirs(pdir, exist_ok=True)
    ok = [plot_kmeans_selection(km_rows, k, os.path.join(pdir, "kmeans_k_selection.png")),
          plot_clusters_2d(xy, labels, profiles, os.path.join(pdir, "clusters_2d.png")),
          plot_cluster_sizes(profiles, os.path.join(pdir, "cluster_sizes.png"))]
    if not all(ok):
        log.warning("Charts skipped: install matplotlib  (pip install matplotlib)")

    # 6) summary.json
    sizes = np.array([p["size"] for p in profiles])
    low_margin = float((margin < 0.02).mean())
    hdb_noise = [r["noise_pct"] for r in hdb_rows]
    summary = {
        "created_at": now_iso(), "started_at": started,
        "minutes_total": round((time.time() - t0) / 60, 1),
        "input": cfg["input"]["embeddings_path"] + " (MiniLM, 384 dimensions, normalized)",
        "dimension_reduction": "none - clustering runs on the full 384D embeddings; "
                               "UMAP 2D is used only for the chart",
        "articles": len(df),
        "algorithms_compared": {
            "centroid_based": "KMeans on all articles, k = "
                              + ", ".join(str(r["k"]) for r in km_rows),
            "density_based": (f"HDBSCAN on a random sample of {cfg['hdbscan']['sample_size']:,} "
                              "articles (too slow on all 58k in 384D)") if hdb_rows else "not run",
        },
        "kmeans_candidates": km_rows,
        "hdbscan_candidates": hdb_rows,
        "final_method": "KMeans",
        "final_k": k,
        "why_this_k": why_k,
        "why_kmeans": (
            "In 384 dimensions every article is almost equally far from every other one, so "
            "density-based HDBSCAN finds very few dense regions: on the sample it marked "
            + (f"{min(hdb_noise):.0f}-{max(hdb_noise):.0f}% " if hdb_noise else "most ")
            + "of the articles as noise and found only a handful of clusters. KMeans assigns "
            "every article to its nearest centre, works well with normalized embeddings "
            "(Euclidean = cosine ranking) and runs in seconds."
        ),
        "noise_handling": "KMeans has no noise label: every article is in a cluster. Articles "
                          "that sit between two clusters have a small 'margin' column, so they "
                          "can be filtered later.",
        "final_metrics": final,
        "seed_stability_ari": {"mean": round(stab_mean, 4), "per_seed": stab_all},
        "confidence": {
            "mean_centroid_similarity": round(float(similarity.mean()), 4),
            "pct_low_margin_below_0.02": round(100 * low_margin, 2),
        },
        "cluster_sizes": {"n_clusters": len(profiles), "min": int(sizes.min()),
                          "max": int(sizes.max()), "median": int(np.median(sizes))},
        "metric_note": "Silhouette in 384D is naturally small; it is used to compare k values "
                       "with each other, not as an absolute quality score.",
        "clusters": [{"cluster_id": p["cluster_id"], "size": p["size"],
                      "top_words": p["top_words"][:6],
                      "examples": p["representative_titles"][:3]} for p in profiles],
        "output_files": [out["cluster_csv"], out["cluster_info"], out["metrics_csv"],
                         out["plots_dir"] + "/*.png"],
        "random_seed": seed,
    }
    update_summary_json(project_path(out["summary_path"]), "clustering", to_builtin(summary))

    # 7) screen report
    log.info("-" * 60)
    log.info(f"Final: KMeans k={k} on 384D | silhouette={final['silhouette']}  "
             f"DB={final['davies_bouldin']} | stability={stab_mean:.3f} | "
             f"sizes {sizes.min():,}-{sizes.max():,} | {summary['minutes_total']} min")
    for p in profiles:
        log.info(f"  #{p['cluster_id']:<3} {p['size']:>6,}  {', '.join(p['top_words'][:6])}")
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
        core = sub[sub["margin"] >= sub["margin"].median()]      # clearly inside a cluster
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
    parser = argparse.ArgumentParser(description="Step 6: clustering on 384D embeddings")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cluster", help="compare KMeans / HDBSCAN and save final clusters")
    p.add_argument("--limit", type=int, default=None, help="use only the first N articles (test)")
    p.add_argument("--k", type=int, default=None, help="force the final number of clusters")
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
