"""
cluster.py - The clustering algorithms, run directly on the 384D MiniLM embeddings.

  run_kmeans()          centroid-based: every article goes to the nearest of k centres
  run_hdbscan()         density-based : finds dense groups by itself, the rest = noise (-1)
  renumber_by_size()    cluster 0 = biggest
  centroid_confidence() how sure each article's cluster is (similarity to its centre)
  seed_stability()      do other random seeds give the same clusters?

The embeddings are normalized (length 1), so Euclidean distance (used by KMeans)
ranks neighbours exactly like cosine similarity.
"""

import warnings

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

NOISE = -1


def run_kmeans(X, k, seed, n_init=10):
    """KMeans: we choose k. Returns labels (0..k-1) and the k centres."""
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    labels = km.fit_predict(X)
    return labels, km.cluster_centers_


def run_hdbscan(X, min_cluster_size, min_samples):
    """HDBSCAN: no k needed. Returns labels (-1 = noise)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        hdb = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, copy=True)
        return hdb.fit_predict(X)


def renumber_by_size(labels, centres):
    """Cluster 0 = biggest, 1 = next ... Centres are re-ordered the same way."""
    counts = np.bincount(labels)
    order = np.argsort(-counts, kind="stable")
    mapping = np.empty_like(order)
    mapping[order] = np.arange(len(order))
    return mapping[labels], centres[order]


def centroid_confidence(X, labels, centres):
    """For every article:
      similarity = cosine similarity to its own cluster centre (higher = more typical)
      margin     = similarity to own centre - similarity to the next-best centre
                   (small margin = the article sits between two clusters)"""
    C = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    sims = X @ C.T                                   # (articles x clusters) cosine similarity
    own = sims[np.arange(len(X)), labels]
    sims[np.arange(len(X)), labels] = -np.inf
    second = sims.max(axis=1)
    return own, own - second


def seed_stability(X, k, base_labels, seeds, n_init):
    """Run KMeans again with other seeds and compare (Adjusted Rand Index, 1 = identical)."""
    scores = []
    for s in seeds:
        other, _ = run_kmeans(X, k, s, n_init)
        scores.append(adjusted_rand_score(base_labels, other))
    return float(np.mean(scores)), [round(float(v), 4) for v in scores]
