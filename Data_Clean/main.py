"""
main.py - Data Cleaning step (Step 2 of the pipeline).

Input : Scraper_Data/scrapped_data.csv   (raw articles from the scraper)
Output: Clean_Data/clean_data.csv        (valid, clean, de-duplicated articles)
        Clean_Data/summary.json          (what was removed and why)
        Clean_Data/removed_records.csv   (every removed article + reason)
        Clean_Data/cleaning.log          (step by step log)

How to run (from the News-Classification folder, venv active):
    python Data_Clean/main.py
"""

import os
import re
import sys
import time

import pandas as pd

from utils import (clean_date, content_fingerprint, find_boilerplate_lines, first_sentences,
                   fix_one_line, fix_text, has_html, has_mojibake, is_valid_url, load_config,
                   non_english_ratio, now_iso, remove_boilerplate, save_json, setup_logger,
                   title_key, word_count)

CLEAN_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CLEAN_DIR)


def project_path(p):
    return os.path.join(PROJECT_DIR, p)


class Cleaner:
    """Runs the cleaning steps one by one and remembers what each step removed."""

    def __init__(self, config, logger):
        self.cfg = config
        self.log = logger
        self.removed = []            # small DataFrames of removed rows (+ reason)
        self.removed_counts = {}     # reason -> how many
        self.operations = []         # list of steps done (for summary.json)

    def drop(self, df, mask, reason, description):
        """Remove the rows where mask is True, and record why."""
        n = int(mask.sum())
        if n:
            gone = df.loc[mask, ["id", "source", "origin", "title"]].copy()
            gone["reason"] = reason
            self.removed.append(gone)
        self.removed_counts[reason] = self.removed_counts.get(reason, 0) + n
        self.operations.append(f"{description}: removed {n}")
        self.log.info(f"{description}: removed {n:,} -> {len(df) - n:,} left")
        return df.loc[~mask].copy()

    def note(self, text):
        self.operations.append(text)
        self.log.info(text)


def main():
    started = now_iso()
    t0 = time.time()
    cfg = load_config(os.path.join(CLEAN_DIR, "config.json"))
    in_path = project_path(sys.argv[1] if len(sys.argv) > 1 else cfg["input_csv"])
    out_path = project_path(cfg["output_csv"])
    log = setup_logger(project_path(cfg["log_path"]))
    c = Cleaner(cfg, log)
    L = cfg["length"]

    # ---------------- 1. Load ----------------
    log.info(f"Reading {in_path} ...")
    df = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    received = len(df)
    missing_before = {col: int((df[col].str.strip() == "").sum())
                      for col in ["title", "source", "origin", "content", "time", "author", "description"]}
    log.info(f"Loaded {received:,} records")

    # ---------------- 2. Basic validity ----------------
    empty_required = (df[cfg["required_fields"]].apply(lambda s: s.str.strip() == "")).any(axis=1)
    df = c.drop(df, empty_required, "missing_required_field", "Empty title/content/origin")

    df = c.drop(df, ~df["origin"].apply(is_valid_url), "invalid_url", "Invalid URL")

    df = c.drop(df, df["origin"].duplicated(keep="first"), "duplicate_url", "Same URL twice")

    # ---------------- 3. Not-an-article pages ----------------
    junk_url = re.compile(cfg["junk_url_pattern"], re.IGNORECASE)
    df = c.drop(df, df["origin"].apply(lambda u: bool(junk_url.search(u))), "junk_url",
                "Not an article (profile/topic/live/video page)")

    junk_title = re.compile("|".join(cfg["junk_title_patterns"]), re.IGNORECASE)
    df = c.drop(df, df["title"].apply(lambda t: bool(junk_title.search(t.strip()))), "junk_title",
                "Junk title (404, sign-in, site name, spam)")

    # ---------------- 4. Fix text ----------------
    mojibake_n = int(df["content"].apply(has_mojibake).sum() + df["title"].apply(has_mojibake).sum())
    html_n = int(df["content"].apply(has_html).sum())
    log.info("Fixing text (HTML entities, broken characters, tags, spaces) ...")
    df["content"] = df["content"].apply(fix_text)
    for col in ["title", "author", "description"]:
        df[col] = df[col].apply(fix_one_line)
    c.note(f"Text normalized: broken characters fixed in {mojibake_n} fields, "
           f"HTML tags removed from {html_n} articles, spaces/newlines normalized")

    # ---------------- 5. Boilerplate lines ----------------
    bp = cfg["boilerplate"]
    boilerplate, counter = find_boilerplate_lines(df["content"], bp["min_repeats"], bp["max_line_chars"])
    before_chars = int(df["content"].str.len().sum())
    df["content"] = df["content"].apply(lambda t: remove_boilerplate(t, boilerplate))
    removed_chars = before_chars - int(df["content"].str.len().sum())
    top_boilerplate = [{"line": line[:120], "articles": counter[line]}
                       for line in sorted(boilerplate, key=lambda x: -counter[x])[:20]]
    c.note(f"Boilerplate: {len(boilerplate)} repeated lines removed "
           f"({removed_chars:,} characters of website junk)")

    # ---------------- 6. Language ----------------
    ratio = df["content"].apply(non_english_ratio)
    df = c.drop(df, ratio > cfg["max_non_english_ratio"], "not_english", "Not English")

    # ---------------- 7. Length ----------------
    words = df["content"].apply(word_count)
    chars = df["content"].str.len()
    too_short = (chars < L["min_content_chars"]) | (words < L["min_content_words"])
    df = c.drop(df, too_short, "too_short", f"Content shorter than {L['min_content_chars']} chars / "
                                            f"{L['min_content_words']} words")
    df = c.drop(df, df["content"].str.len() > L["max_content_chars"], "too_long",
                f"Content longer than {L['max_content_chars']} chars (live blogs)")
    df = c.drop(df, df["title"].apply(word_count) < L["min_title_words"], "short_title",
                f"Title shorter than {L['min_title_words']} words")

    # ---------------- 8. Duplicates (keep the longest version) ----------------
    df["content_length"] = df["content"].str.len()
    df = df.sort_values("content_length", ascending=False)
    df["_title_key"] = df["title"].apply(title_key)
    df = c.drop(df, df["_title_key"].duplicated(keep="first"), "duplicate_title",
                "Duplicate title (same news, different URL)")
    n_chars = cfg["duplicates"]["content_prefix_chars"]
    df["_fp"] = df["content"].apply(lambda t: content_fingerprint(t, n_chars))
    df = c.drop(df, df["_fp"].duplicated(keep="first"), "duplicate_content",
                f"Duplicate content (same first {n_chars} characters)")

    # ---------------- 9. Dates ----------------
    min_year = cfg["date"]["min_year"]
    original_time = df["time"]
    df["time"] = df["time"].apply(lambda v: clean_date(v, min_year))
    bad_dates = int(((original_time.str.strip() != "") & (df["time"] == "")).sum())
    empty_time = df["time"] == ""
    df.loc[empty_time, "time"] = df.loc[empty_time, "scraped_at"].str[:10]
    c.note(f"Dates standardized to YYYY-MM-DD ({bad_dates} invalid dates cleared); "
           f"{int(empty_time.sum())} missing dates filled with the scraping date")

    # ---------------- 10. Missing values ----------------
    mv = cfg["missing_values"]
    no_author = df["author"] == ""
    df.loc[no_author, "author"] = mv["author"]
    no_desc = df["description"] == ""
    df.loc[no_desc, "description"] = df.loc[no_desc, "content"].apply(
        lambda t: first_sentences(t, mv["description_sentences"]))
    c.note(f"Missing values: author -> '{mv['author']}' for {int(no_author.sum())} articles; "
           f"description made from first {mv['description_sentences']} sentences "
           f"for {int(no_desc.sum())} articles")

    # ---------------- 11. Final columns + save ----------------
    df["content_length"] = df["content"].str.len()
    df["word_count"] = df["content"].apply(word_count)
    df = df.sort_values(["source", "time"]).reset_index(drop=True)
    columns = ["id", "title", "source", "origin", "content", "time", "author", "description",
               "section", "discovered_via", "fetch_method", "content_length", "word_count",
               "scraped_at"]
    df = df[columns]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")

    removed_path = os.path.join(os.path.dirname(out_path), "removed_records.csv")
    if c.removed:
        pd.concat(c.removed).to_csv(removed_path, index=False, encoding="utf-8")

    # ---------------- 12. Summary ----------------
    years = df["time"].str[:4].value_counts().sort_index()
    summary = {
        "run": {"started_at": started, "finished_at": now_iso(),
                "seconds": round(time.time() - t0, 1),
                "input": cfg["input_csv"], "output": cfg["output_csv"]},
        "records_received": received,
        "records_removed": received - len(df),
        "valid_records_remaining": len(df),
        "removed_by_reason": c.removed_counts,
        "duplicates_identified": {k: c.removed_counts.get(k, 0)
                                  for k in ["duplicate_url", "duplicate_title", "duplicate_content"]},
        "missing_fields_before_cleaning": missing_before,
        "missing_fields_after_cleaning": {col: int((df[col].str.strip() == "").sum())
                                          for col in ["title", "source", "origin", "content",
                                                      "time", "author", "description"]},
        "cleaning_operations": c.operations,
        "top_boilerplate_lines_removed": top_boilerplate,
        "articles_per_source": df["source"].value_counts().to_dict(),
        "articles_per_year": {k: int(v) for k, v in years.items()},
        "content_length": {"min": int(df["content_length"].min()),
                           "median": int(df["content_length"].median()),
                           "mean": int(df["content_length"].mean()),
                           "max": int(df["content_length"].max())},
        "word_count": {"min": int(df["word_count"].min()),
                       "median": int(df["word_count"].median()),
                       "max": int(df["word_count"].max())},
        "config_used": cfg,
    }
    save_json(project_path(cfg["summary_path"]), summary)

    log.info("-" * 60)
    log.info(f"Received: {received:,} | Removed: {received - len(df):,} | Clean: {len(df):,}")
    log.info(f"Saved: {out_path}")
    log.info(f"Summary: {project_path(cfg['summary_path'])}")


if __name__ == "__main__":
    main()