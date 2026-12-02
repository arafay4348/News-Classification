"""
eval_cluster.py - How good are the clusters?

  compute_metrics()   Silhouette, Davies-Bouldin, Calinski-Harabasz
  cluster_profiles()  per cluster: size, top words, top sources, most typical titles
  plot_*()            PNG charts for the report (needs matplotlib)

Metric guide:
  Silhouette          -1..1, higher = better  (own cluster close, other clusters far)
  Davies-Bouldin      0..inf, lower = better  (clusters compact and well separated)
  Calinski-Harabasz   0..inf, higher = better (between-cluster spread / within-cluster spread)
Note: in 384 dimensions every article is far from every other one, so silhouette is
naturally small (around 0.05). Compare k values with each other, not with 2D/10D scores.
"""

import os
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

NOISE = -1

# light-mode chart colours (validated categorical order + neutral inks)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS, OTHER = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d9d9d9"

EXTRA_STOP = {"said", "says", "new", "year", "years", "just", "like", "also", "one", "two",
              "people", "time", "according", "including", "week", "day", "told", "make", "way",
              "despite", "features", "include", "using", "set", "aims", "amid", "highlights"}
STOP = ENGLISH_STOP_WORDS | EXTRA_STOP
WORD_RE = re.compile(r"[a-z][a-z'\-]{2,}")


def compute_metrics(X, labels, sample_size, seed, sil_metric="cosine"):
    """Metrics on points with a cluster (noise left out). Returns a dict."""
    mask = labels != NOISE
    Xc, lc = X[mask], labels[mask]
    n_clusters = len(np.unique(lc))
    out = {
        "n_clusters": n_clusters,
        "noise_pct": round(100 * (~mask).mean(), 2),
        "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
    }
    if n_clusters < 2:
        return out
    out["silhouette"] = round(float(silhouette_score(
        Xc, lc, metric=sil_metric, sample_size=min(sample_size, len(Xc)), random_state=seed)), 4)
    out["davies_bouldin"] = round(float(davies_bouldin_score(Xc, lc)), 4)
    out["calinski_harabasz"] = round(float(calinski_harabasz_score(Xc, lc)), 1)
    return out


def top_words(texts, n):
    counts = Counter()
    for t in texts:
        words = set(WORD_RE.findall(str(t).lower()))      # each word once per article
        counts.update(w for w in words if w not in STOP)
    return [w for w, _ in counts.most_common(n)]


def cluster_profiles(df, labels, similarity, cfg_profile):
    """One dict per cluster. 'Typical' titles = articles most similar to the centre.
    This file is the input for Step 7 (LLM labelling)."""
    profiles = []
    for c in range(labels.max() + 1):
        idx = np.where(labels == c)[0]
        typical = idx[np.argsort(-similarity[idx])[: cfg_profile["representative_titles"]]]
        sub = df.iloc[idx]
        profiles.append({
            "cluster_id": c,
            "size": len(idx),
            "pct": round(100 * len(idx) / len(df), 2),
            "mean_similarity": round(float(similarity[idx].mean()), 4),
            "top_words": top_words(sub["title"].fillna("") + " " + sub["summary"].fillna(""),
                                   cfg_profile["top_words"]),
            "top_sources": sub["source"].value_counts().head(cfg_profile["top_sources"]).to_dict(),
            "representative_titles": df["title"].iloc[typical].tolist(),
        })
    return profiles


# ----------------------------------------------------------------------
# charts
# ----------------------------------------------------------------------

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_kmeans_selection(rows, final_k, path):
    """Two small charts side by side: Silhouette vs k, Davies-Bouldin vs k.
    The chosen k is marked."""
    plt = _plt()
    if plt is None or not rows:
        return False
    ks = [r["k"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in [(axes[0], "silhouette", "Silhouette, cosine (higher is better)"),
                           (axes[1], "davies_bouldin", "Davies-Bouldin (lower is better)")]:
        vals = [r[key] for r in rows]
        ax.plot(ks, vals, color=SERIES[0], linewidth=2, marker="o", markersize=6)
        i = ks.index(final_k)
        ax.plot([final_k], [vals[i]], marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.5)
        ax.annotate(f"chosen k={final_k}", (final_k, vals[i]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9, color=INK)
        ax.margins(y=0.2)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("k (number of clusters)", fontsize=9, color=INK_2)
        _style(ax)
    fig.suptitle("KMeans on 384D embeddings: choosing k", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_clusters_2d(xy, labels, profiles, path, n_highlight=8):
    """2D map (UMAP 2D, only for the picture). The 8 biggest clusters get a colour,
    the rest are grey: more than 8 colours cannot be told apart."""
    plt = _plt()
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(10, 8))
    top = [p["cluster_id"] for p in profiles[:n_highlight]]
    rest = ~np.isin(labels, top)
    if rest.any():
        ax.scatter(xy[rest, 0], xy[rest, 1], s=1.5, color=OTHER, linewidths=0,
                   label=f"Other {len(profiles) - len(top)} clusters")
    for i, c in enumerate(top):
        m = labels == c
        name = ", ".join(profiles[c]["top_words"][:3])
        ax.scatter(xy[m, 0], xy[m, 1], s=2, color=SERIES[i], linewidths=0,
                   label=f"#{c}: {name} ({m.sum():,})")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"KMeans clusters (k={len(profiles)}, computed in 384D, drawn with UMAP 2D)",
                 fontsize=12, color=INK, loc="left")
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                    fontsize=9, markerscale=6, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", bbox_extra_artists=[leg])
    plt.close(fig)
    return True


def plot_cluster_sizes(profiles, path):
    """Horizontal bars: articles per cluster, biggest at top."""
    plt = _plt()
    if plt is None:
        return False
    names = [f"#{p['cluster_id']} {', '.join(p['top_words'][:3])}" for p in profiles]
    sizes = [p["size"] for p in profiles]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.4 * len(profiles) + 1)))
    y = np.arange(len(profiles))[::-1]
    ax.barh(y, sizes, color=SERIES[0], height=0.7)
    for yi, s in zip(y, sizes):
        ax.text(s, yi, f" {s:,}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xlabel("Articles", fontsize=9, color=INK_2)
    ax.set_title("Articles per cluster", fontsize=12, color=INK, loc="left")
    ax.margins(x=0.1)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_category_sizes(counts, path):
    """Horizontal bars: articles per final category (Step 7)."""
    plt = _plt()
    if plt is None:
        return False
    names, sizes = list(counts.index), list(counts.values)
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.4 * len(names) + 1)))
    y = np.arange(len(names))[::-1]
    ax.barh(y, sizes, color=SERIES[0], height=0.7)
    for yi, s in zip(y, sizes):
        ax.text(s, yi, f" {s:,}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xlabel("Articles", fontsize=9, color=INK_2)
    ax.set_title("Articles per category", fontsize=12, color=INK, loc="left")
    ax.margins(x=0.1)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
