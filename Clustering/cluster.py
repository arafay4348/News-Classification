"""
cluster.py - The clustering algorithms.

  run_kmeans()     centroid-based: every article goes to the nearest of k centres
  run_hdbscan()    density-based : finds dense groups by itself, sparse points = noise (-1)
  reassign_noise() gives each noise article the cluster most of its neighbours belong to
  centroids()      average point of every cluster
"""

import warnings

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.neighbors import KNeighborsClassifier

NOISE = -1


def run_kmeans(X, k, seed, n_init=10):
    """KMeans: we choose k. Returns labels (0..k-1) and the k centres."""
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    labels = km.fit_predict(X)
    return labels, km.cluster_centers_


def run_hdbscan(X, min_cluster_size, min_samples, selection_method="eom"):
    """HDBSCAN: no k needed.
    min_cluster_size -> smallest group that counts as a topic
    min_samples      -> how strict 'dense' is (higher = more noise)
    Returns labels (-1 = noise) and a 0..1 strength of membership per article."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        hdb = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=selection_method,
            copy=True,
        )
        labels = hdb.fit_predict(X)
    return labels, hdb.probabilities_


def renumber_by_size(labels, also=None):
    """Cluster 0 = biggest, 1 = next ... (noise stays -1). Easier to read.
    'also' = a second label array (same cluster ids) renumbered the same way."""
    ids, counts = np.unique(labels[labels != NOISE], return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    mapping = {old: new for new, old in enumerate(order)}
    new = np.array([mapping.get(l, NOISE) for l in labels])
    if also is None:
        return new
    return new, np.array([mapping.get(l, NOISE) for l in also])


def reassign_noise(X, labels, n_neighbors=15):
    """Noise handling: no extra 'Other' class.
    For every noise article look at its n nearest clustered articles and take
    the cluster most of them belong to. Confidence = share of neighbours that agree."""
    labels = labels.copy()
    noise = labels == NOISE
    confidence = np.ones(len(labels))
    if noise.any() and (~noise).any():
        knn = KNeighborsClassifier(n_neighbors=n_neighbors)
        knn.fit(X[~noise], labels[~noise])
        proba = knn.predict_proba(X[noise])
        labels[noise] = knn.classes_[proba.argmax(axis=1)]
        confidence[noise] = proba.max(axis=1)
    return labels, noise, confidence


def centroids(X, labels):
    """Mean point of each cluster (row c = cluster c)."""
    n = labels.max() + 1
    return np.vstack([X[labels == c].mean(axis=0) for c in range(n)])
