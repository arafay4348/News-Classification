"""
features.py - Step 5: Feature engineering.

We turn every article into numbers (a vector) that keeps its MEANING:
  1. text = title (twice) + summary        -> the title holds the topic most clearly
  2. sentence-embedding model (MiniLM)      -> 384 numbers per article
  3. normalize every vector to length 1     -> cosine similarity works correctly
  4. UMAP 384 -> 10 numbers                 -> input for clustering (Step 6)
     UMAP 384 -> 2 numbers                  -> x/y points for charts in the report

Why embeddings and not TF-IDF?
  Articles about the same topic often use different words ("Green Shirts", "Pakistan team").
  Embeddings capture meaning; TF-IDF only counts exact words and gives huge sparse vectors
  (tens of thousands of columns) that work badly with density-based clustering (DBSCAN).
"""

import random
import time

import numpy as np


def set_seed(seed):
    """Same seed -> same results every run (PRD: reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def build_text(title, summary, title_repeat, max_summary_words):
    """'Title. Title. Summary...'  (summary cut to max_summary_words words)."""
    title = (title or "").strip().rstrip(".")
    summary = " ".join((summary or "").split()[:max_summary_words])
    parts = [title + "."] * title_repeat + [summary]
    return " ".join(p for p in parts if p.strip(". "))


def embed_texts(texts, model_name, batch_size, normalize, logger, encoder=None):
    """
    Returns a float32 matrix: one row per text.
    'encoder' can be given for tests; normally the SentenceTransformer model is loaded.
    The model is downloaded from Hugging Face the first time (~90 MB) and cached.
    """
    if encoder is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model {model_name} ...")
        encoder = SentenceTransformer(model_name, device="cpu")
    t0 = time.time()
    vectors = encoder.encode(texts, batch_size=batch_size, show_progress_bar=True,
                             convert_to_numpy=True, normalize_embeddings=normalize)
    logger.info(f"Embeddings: {vectors.shape} in {time.time() - t0:.0f}s")
    return vectors.astype(np.float32)


def reduce_umap(vectors, params, seed, logger, name):
    """UMAP: keeps neighbours close together while using far fewer numbers."""
    import umap
    t0 = time.time()
    reducer = umap.UMAP(n_components=params["n_components"], n_neighbors=params["n_neighbors"],
                        min_dist=params["min_dist"], metric=params["metric"], random_state=seed)
    out = reducer.fit_transform(vectors).astype(np.float32)
    logger.info(f"UMAP {name}: {vectors.shape[1]} -> {out.shape[1]} dims in {time.time() - t0:.0f}s")
    return out


def nearest_neighbour_examples(vectors, titles, n_examples, seed, k=3):
    """
    Sanity check for the report: for a few random articles, show the 3 most similar
    articles (cosine similarity). If the features are good, the neighbours share the topic.
    """
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(titles), size=min(n_examples, len(titles)), replace=False)
    examples = []
    for i in picks:
        sims = vectors @ vectors[i]                 # vectors are normalized -> dot = cosine
        sims[i] = -1
        best = np.argsort(-sims)[:k]
        examples.append({
            "article": titles[i],
            "most_similar": [{"title": titles[j], "similarity": round(float(sims[j]), 3)} for j in best],
        })
    return examples
