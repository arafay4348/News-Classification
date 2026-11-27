"""
feeds.py - PHASE 1 (part A): read RSS feeds and collect article links.

For every feed in config["rss_sources"] we get a list of items.
Each item already has some data from the feed (title, date, author, description).
Later the full article text is taken from the article page itself.
Feeds are downloaded 10 at a time (parallel) to save time.
"""

from concurrent.futures import ThreadPoolExecutor

import feedparser
import requests
from bs4 import BeautifulSoup

from utils import normalize_url


def _clean_html_text(text):
    """RSS descriptions sometimes contain HTML tags; keep only the text."""
    if not text:
        return ""
    return BeautifulSoup(text, "lxml").get_text(" ", strip=True)


def _download_feed(feed_url, user_agents, timeout):
    """Try each User-Agent until the feed works. Returns (parsed_feed or None, status)."""
    status = None
    for ua in user_agents:
        try:
            r = requests.get(feed_url, headers={"User-Agent": ua}, timeout=timeout)
        except requests.RequestException as e:
            return None, type(e).__name__
        status = r.status_code
        if 200 <= status < 300:
            parsed = feedparser.parse(r.content)
            if parsed.entries:
                return parsed, status
    return None, status


def collect_rss_items(config, logger):
    """
    Returns:
      items      -> list of dicts, one per article link found
      feed_stats -> list of dicts, one per feed (for summary.json)
    """
    s = config["settings"]
    skip_words = config["crawler"]["skip_url_words"]
    jobs = [(src, section, url) for src in config["rss_sources"]
            for section, url in src["feeds"].items()]

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(
            lambda j: _download_feed(j[2], s["user_agents"], s["timeout_seconds"]), jobs))

    items, feed_stats = [], []
    for (source, section, feed_url), (parsed, status) in zip(jobs, results):
        stat = {"source": source["name"], "section": section, "url": feed_url,
                "status": status, "items": 0}
        if parsed is None:
            logger.warning(f"RSS failed {source['name']}/{section}: {status}")
            feed_stats.append(stat)
            continue
        for e in parsed.entries:
            url = normalize_url(e.get("link", ""))
            if not url or any(w in url.lower() for w in skip_words):   # e.g. /video/
                continue
            items.append({
                "url": url,
                "source": source["name"],
                "section": section,
                "method": source.get("method", "auto"),
                "rss_title": e.get("title", ""),
                "rss_description": _clean_html_text(e.get("summary", "")),
                "rss_author": e.get("author", ""),
                # DW (RDF format) uses 'updated' instead of 'published'
                "rss_time": e.get("published") or e.get("updated") or "",
            })
        stat["items"] = len(parsed.entries)
        feed_stats.append(stat)
        logger.info(f"RSS ok {source['name']}/{section}: {len(parsed.entries)} items")

    return items, feed_stats