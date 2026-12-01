"""
main.py - Entry point of the Preprocessing module.

Steps of this module (PRD folder: Preprocessing/):
  summarize -> Step 3: article summaries with open-source LLM APIs   (summarizer.py)
  merge     -> Step 4: save clean + summarized data together          (this file)
  features  -> Step 5: feature engineering (embeddings + UMAP)        (features.py)
  split     -> train / val / test split                               (split.py, later)

How to run (from the News-Classification folder, venv active):
    python Preprocessing/main.py summarize --limit 20      # small first run
    python Preprocessing/main.py summarize                 # all articles (resumes automatically)
    python Preprocessing/main.py summarize --providers openrouter-nemo
    python Preprocessing/main.py merge                     # build summarized_data.csv + summary.json
    python Preprocessing/main.py features                  # embeddings + UMAP -> processed_data.csv
"""

import argparse
import json
import logging
import os
import statistics
import sys
import threading
import time

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from summarizer import Provider, ProgressStore, now_iso, run_summarization

PRE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(PRE_DIR)


def project_path(p):
    return os.path.join(PROJECT_DIR, p)


def load_config():
    with open(os.path.join(PRE_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def setup_logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger = logging.getLogger("preprocessing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(threadName)s | %(message)s")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(logging.WARNING)              # screen: only warnings, so the progress bar stays clean
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def update_summary_json(path, section, data):
    """summary.json is shared by several steps: update only our own section."""
    summary = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary[section] = data
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------
# summarize
# ----------------------------------------------------------------------

def cmd_summarize(args, cfg):
    scfg = cfg["summarization"]
    load_dotenv(project_path(".env"))                 # reads the API key (OPENROUTER_API_KEY)
    log = setup_logger(project_path(scfg["log_path"]))

    df = pd.read_csv(project_path(scfg["input_csv"]), dtype=str, keep_default_na=False)
    store = ProgressStore(project_path(scfg["progress_csv"]))
    todo = df[~df["id"].isin(store.done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"Articles: {len(df):,} | already summarized: {len(store.done):,} | this run: {len(todo):,}")
    if todo.empty:
        print("Nothing to do. Run:  python Preprocessing/main.py merge")
        return

    wanted = {n.strip() for n in args.providers.split(",")} if args.providers else None
    providers = [Provider(p, scfg, log) for p in scfg["providers"]
                 if p["enabled"] and (wanted is None or p["name"] in wanted)]
    providers = [p for p in providers if p.active]
    if not providers:
        print("No provider is active. Check .env keys and config.json.")
        return
    print("Providers: " + ", ".join(f"{p.name} ({p.model}, {p.parallel} parallel)" for p in providers))
    log.info(f"Start: {len(todo)} articles, providers={[p.name for p in providers]}")

    started, t0 = now_iso(), time.time()
    pbar = tqdm(total=len(todo), desc="Summaries", unit="art", dynamic_ncols=True)
    stop = threading.Event()
    failed, remaining = run_summarization(todo.to_dict("records"), providers, store, scfg,
                                          log, pbar, stop)
    pbar.close()
    store.close()

    if failed:
        fpath = project_path(scfg["failed_csv"])
        old = pd.read_csv(fpath, dtype=str) if os.path.exists(fpath) else pd.DataFrame()
        pd.concat([old, pd.DataFrame(failed)]).drop_duplicates("id", keep="last").to_csv(fpath, index=False)

    run_info = {
        "started_at": started, "finished_at": now_iso(),
        "minutes": round((time.time() - t0) / 60, 1),
        "requested": len(todo), "failed": len(failed), "not_processed": remaining,
        "providers": {p.name: {"model": p.model, "requests_sent": p.sent, "ok": p.ok,
                               "errors": p.errors, "tokens_used": p.tokens_used,
                               "still_active": p.active} for p in providers},
    }
    log.info(f"Run finished: {json.dumps(run_info)}")
    runs_path = project_path(os.path.join(os.path.dirname(scfg["progress_csv"]), "summarization_runs.jsonl"))
    with open(runs_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(run_info) + "\n")

    done_now = len(store.done)
    print(f"\nDone this run: {sum(p.ok for p in providers):,} | failed: {len(failed)} | "
          f"left in queue: {remaining}")
    print(f"Total summarized: {done_now:,} / {len(df):,}")
    if done_now < len(df):
        print("Run the same command again to continue.")
    else:
        print("All done! Next:  python Preprocessing/main.py merge")


# ----------------------------------------------------------------------
# merge
# ----------------------------------------------------------------------

def cmd_merge(args, cfg):
    scfg = cfg["summarization"]
    df = pd.read_csv(project_path(scfg["input_csv"]), dtype=str, keep_default_na=False)
    prog = pd.read_csv(project_path(scfg["progress_csv"]), dtype=str, keep_default_na=False)
    prog = prog.drop_duplicates("id", keep="last")

    merged = df.merge(prog, on="id", how="inner")
    out = project_path(scfg["output_csv"])
    merged.to_csv(out, index=False, encoding="utf-8")

    runs_path = project_path(os.path.join(os.path.dirname(scfg["progress_csv"]), "summarization_runs.jsonl"))
    runs = []
    if os.path.exists(runs_path):
        with open(runs_path, encoding="utf-8") as f:
            runs = [json.loads(line) for line in f if line.strip()]
    failed_path = project_path(scfg["failed_csv"])
    failed_ids = set(pd.read_csv(failed_path, dtype=str)["id"]) if os.path.exists(failed_path) else set()
    failed_ids -= set(prog["id"])

    sent = pd.to_numeric(merged["summary_sentences"])
    words = pd.to_numeric(merged["summary_words"])
    providers_cfg = [{k: v for k, v in p.items() if k != "api_key_env"} | {"api_key": "from .env (not stored)"}
                     for p in scfg["providers"]]
    data = {
        "created_at": now_iso(),
        "input_articles": len(df),
        "summarized": len(merged),
        "failed": len(failed_ids),
        "not_summarized_yet": len(df) - len(merged),
        "per_provider": merged["provider"].value_counts().to_dict(),
        "per_model": merged["model"].value_counts().to_dict(),
        "summary_sentences": {"min": int(sent.min()), "mean": round(float(sent.mean()), 2),
                              "max": int(sent.max()), "distribution": sent.value_counts().sort_index().to_dict()},
        "summary_words": {"min": int(words.min()), "median": int(words.median()), "max": int(words.max())},
        "total_tokens_used": int(pd.to_numeric(merged["tokens"]).sum()),
        "input_strategy": f"title + description + first {scfg['max_input_words']} words of the article",
        "prompt_template": scfg["prompt_template"],
        "settings": {k: scfg[k] for k in ["max_input_words", "max_sentences", "min_summary_chars",
                                         "temperature", "max_output_tokens", "max_attempts_per_article"]},
        "providers": providers_cfg,
        "runs": runs,
    }
    data["summary_sentences"]["distribution"] = {str(k): int(v) for k, v in
                                                 data["summary_sentences"]["distribution"].items()}
    update_summary_json(project_path(scfg["summary_path"]), "summarization", data)
    print(f"Merged {len(merged):,} of {len(df):,} articles -> {out}")
    print(f"Per provider: {data['per_provider']}")
    print(f"Sentences per summary: {data['summary_sentences']}")
    print(f"Summary: {project_path(scfg['summary_path'])}")


# ----------------------------------------------------------------------
# features
# ----------------------------------------------------------------------

def cmd_features(args, cfg):
    import numpy as np
    from features import (build_text, embed_texts, nearest_neighbour_examples, reduce_umap,
                          set_seed)

    fcfg = cfg["features"]
    log = setup_logger(project_path(fcfg["log_path"]))
    for h in log.handlers:                       # show INFO on screen too for this step
        h.setLevel(logging.INFO)
    set_seed(fcfg["random_seed"])
    started, t0 = now_iso(), time.time()

    cols = ["id", "title", "source", "origin", "time", "section", "author", "summary"]
    df = pd.read_csv(project_path(fcfg["input_csv"]), dtype=str, keep_default_na=False, usecols=cols)
    if args.limit:
        df = df.head(args.limit)
    log.info(f"Loaded {len(df):,} articles")

    # 1. text for the model
    df["embedding_text"] = [build_text(t, s, fcfg["title_repeat"], fcfg["max_summary_words"])
                            for t, s in zip(df["title"], df["summary"])]
    empty = int((df["embedding_text"].str.strip() == "").sum())

    # 2. embeddings (or reuse the saved file when only UMAP should be redone)
    emb_path = project_path(fcfg["embeddings_path"])
    if args.reuse_embeddings and os.path.exists(emb_path):
        vectors = np.load(emb_path)
        log.info(f"Reusing saved embeddings {vectors.shape}")
    else:
        vectors = embed_texts(df["embedding_text"].tolist(), fcfg["embedding_model"],
                              fcfg["batch_size"], fcfg["normalize_embeddings"], log)
        np.save(emb_path, vectors)
    t_embed = time.time() - t0

    # 3. UMAP
    u_cluster = reduce_umap(vectors, fcfg["umap_cluster"], fcfg["random_seed"], log, "for clustering")
    np.save(project_path(fcfg["umap_cluster_path"]), u_cluster)
    u_2d = reduce_umap(vectors, fcfg["umap_2d"], fcfg["random_seed"], log, "2D for charts")
    np.save(project_path(fcfg["umap_2d_path"]), u_2d)

    # 4. processed_data.csv: article info + references to the stored vectors (+ 2D points)
    df["embedding_row"] = np.arange(len(df))
    df["umap_x"] = np.round(u_2d[:, 0], 4)
    df["umap_y"] = np.round(u_2d[:, 1], 4)
    out = project_path(fcfg["output_csv"])
    df.to_csv(out, index=False, encoding="utf-8")

    # 5. summary.json -> "features" section
    norms = np.linalg.norm(vectors, axis=1)
    data = {
        "created_at": now_iso(), "started_at": started,
        "minutes_total": round((time.time() - t0) / 60, 1),
        "minutes_embeddings": round(t_embed / 60, 1),
        "articles": len(df), "empty_texts": empty,
        "representation": "sentence embeddings (semantic); TF-IDF not used",
        "justification": ("Articles on the same topic often use different words; embeddings capture "
                          "meaning while TF-IDF only counts exact words and produces very large sparse "
                          "vectors that suit density-based clustering poorly."),
        "input_text": f"title x{fcfg['title_repeat']} + summary (max {fcfg['max_summary_words']} words)",
        "embedding_model": fcfg["embedding_model"],
        "embedding_dimensions": int(vectors.shape[1]),
        "normalized": bool(fcfg["normalize_embeddings"]),
        "vector_norm_mean": round(float(norms.mean()), 4),
        "dimensionality_reduction": {
            "for_clustering": {**fcfg["umap_cluster"], "file": fcfg["umap_cluster_path"]},
            "for_charts": {**fcfg["umap_2d"], "file": fcfg["umap_2d_path"]},
        },
        "files": {"processed_csv": fcfg["output_csv"], "embeddings": fcfg["embeddings_path"]},
        "random_seed": fcfg["random_seed"],
        "sanity_check_nearest_neighbours": nearest_neighbour_examples(
            vectors, df["title"].tolist(), fcfg["sanity_check_examples"], fcfg["random_seed"]),
    }
    update_summary_json(project_path(fcfg["summary_path"]), "features", data)

    log.info("-" * 60)
    log.info(f"Articles: {len(df):,} | embedding dims: {vectors.shape[1]} | "
             f"UMAP: {u_cluster.shape[1]}D + 2D | total {data['minutes_total']} min")
    log.info(f"Saved: {out}")
    for ex in data["sanity_check_nearest_neighbours"][:3]:
        log.info(f"Example: {ex['article'][:80]}")
        for nb in ex["most_similar"]:
            log.info(f"    {nb['similarity']:.2f}  {nb['title'][:80]}")


def main():
    parser = argparse.ArgumentParser(description="Preprocessing: summarization (+ features, split later)")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summarize", help="create summaries with LLM APIs")
    s.add_argument("--limit", type=int, help="only this many articles (for a first test)")
    s.add_argument("--providers", help="comma list of provider names from config.json")
    sub.add_parser("merge", help="join summaries with the clean data")
    f = sub.add_parser("features", help="embeddings + UMAP (Step 5)")
    f.add_argument("--limit", type=int, help="only the first N articles (quick test)")
    f.add_argument("--reuse-embeddings", action="store_true",
                   help="do not recompute embeddings, only redo UMAP")
    args = parser.parse_args()

    cfg = load_config()
    if args.command == "summarize":
        cmd_summarize(args, cfg)
    elif args.command == "merge":
        cmd_merge(args, cfg)
    elif args.command == "features":
        cmd_features(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
