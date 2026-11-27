"""
main.py - Entry point of the scraping module (runs all 3 phases).

  PHASE 1  Discovery  : RSS feeds (feeds.py) + website crawling (start pages -> article links)
  PHASE 2  Fetching   : static first (request_scraper.py), browser if needed (selenium_scraper.py)
  PHASE 3  Extraction : trafilatura takes the article text + metadata -> scrapped_data.csv

One worker thread per website runs at the same time (parallel),
and every worker waits 'delay_per_site_seconds' between its own requests (polite).

How to run (from the News-Classification folder, venv active):
    python Scraping/main.py --test          # small test run (~10 articles per site)
    python Scraping/main.py                 # full run
    python Scraping/main.py --no-selenium   # only static scraping
Stop any time with Ctrl+C. Running again continues where it stopped (resume).
"""

import argparse
import csv
import os
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import trafilatura
from tqdm import tqdm

from feeds import collect_rss_items
from request_scraper import RequestScraper
from selenium_scraper import SeleniumScraper
from utils import (CSVWriter, RobotsChecker, extract_links, get_domain, load_config,
                   load_done_urls, looks_like_article, make_id, normalize_url, now_iso,
                   same_site, save_json, setup_logger)

# Paths: this file is in <project>/Scraping/, data paths in config are relative to <project>
SCRAPING_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRAPING_DIR)


def project_path(p):
    return os.path.join(PROJECT_DIR, p)


# ----------------------------------------------------------------------
# Shared state for all workers
# ----------------------------------------------------------------------

class Context:
    """Things every worker needs: tools, settings, counters and the 'seen' set."""

    def __init__(self, config, logger, writer, done_urls, target, args):
        s = config["settings"]
        self.config = config
        self.logger = logger
        self.writer = writer
        self.args = args
        self.target = target
        self.delay = s["delay_per_site_seconds"]
        self.min_len = s["min_content_length"]
        self.skip_words = config["crawler"]["skip_url_words"]
        self.max_depth = config["crawler"]["max_depth"]

        self.static = RequestScraper(s["user_agents"], s["timeout_seconds"], s["max_retries"])
        self.dynamic = SeleniumScraper(s["user_agents"][0], browsers=s["browsers"],
                                       timeout=s["browser_timeout_seconds"], logger=logger)
        self.max_fail_streak = s["give_up_after_failures"]
        if args.no_selenium:
            self.dynamic.available = False
        self.robots = RobotsChecker(s["user_agents"][0], enabled=s["respect_robots_txt"])

        self.stats = Counter()
        self.total_saved = len(done_urls)
        self.stop = False
        self._seen = set(done_urls)      # URLs already scraped or already taken by a worker
        self._lock = threading.Lock()
        self.pbar = tqdm(total=target, initial=min(self.total_saved, target),
                         desc="Articles", unit="art", dynamic_ncols=True)

    def claim(self, url):
        """Return True only for the FIRST worker that asks for this URL (no duplicates)."""
        with self._lock:
            if url in self._seen:
                return False
            self._seen.add(url)
            return True

    def unclaim(self, url):
        """Give a URL back (used when the internet was down and we want to try it again)."""
        with self._lock:
            self._seen.discard(url)

    def count(self, key, n=1):
        with self._lock:
            self.stats[key] += n

    def saved_one(self):
        with self._lock:
            self.total_saved += 1
            self.stats["saved_this_run"] += 1
            if self.total_saved >= self.target:
                self.stop = True
        self.pbar.update(1)


# ----------------------------------------------------------------------
# Build one task per website
# ----------------------------------------------------------------------

def build_tasks(config, rss_items, args):
    """
    Every website (domain) gets exactly ONE task, so one worker = one website.
    A task has:
      start_urls -> section pages to crawl (from crawl_sites)
      seeds      -> article links that came from RSS feeds
    """
    default_max = config["crawler"]["default_max_articles_per_site"]
    tasks = []

    for site in config["crawl_sites"]:
        tasks.append({
            "name": site["name"].replace("-Web", ""),
            "domain": site["domain"],
            "method": site.get("method", "auto"),
            "start_urls": site["start_urls"],
            "seeds": [],
            "max_articles": site.get("max_articles", default_max),
        })

    for item in rss_items:
        for t in tasks:                                  # website already has a task?
            if same_site(item["url"], t["domain"]):
                t["seeds"].append(item)
                break
        else:                                            # no -> new task for it
            tasks.append({
                "name": item["source"],
                "domain": get_domain(item["url"]),
                "method": item["method"],
                "start_urls": [],
                "seeds": [item],
                "max_articles": default_max,
            })

    if args.sites:
        wanted = {n.strip().lower() for n in args.sites.split(",")}
        tasks = [t for t in tasks if t["name"].lower() in wanted]
    if args.max_per_site:
        for t in tasks:
            t["max_articles"] = min(t["max_articles"], args.max_per_site)
    return tasks


# ----------------------------------------------------------------------
# Phase 3: article extraction
# ----------------------------------------------------------------------

def extract_article(html, url, rss, task, how, ctx):
    """
    Use trafilatura to take the main article text + metadata from the HTML.
    RSS data fills the gaps (e.g. when the page has no author tag).
    Returns a row dict, or None if this is not a usable article.
    """
    try:
        doc = trafilatura.bare_extraction(
            html, url=url, with_metadata=True,
            include_comments=False, include_tables=False,
        )
        if doc is not None and not isinstance(doc, dict):
            doc = doc.as_dict()                  # trafilatura 2.x returns an object
    except Exception:
        doc = None
    if not doc:
        return None

    text = (doc.get("text") or "").strip()
    if len(text) < ctx.min_len:
        return None
    rss = rss or {}
    title = (doc.get("title") or rss.get("rss_title") or "").strip()
    if not title:
        return None

    path_parts = [p for p in url.split("/")[3:] if p]
    section = rss.get("section") or (path_parts[0] if len(path_parts) > 1 else "")

    return {
        "id": make_id(url),
        "title": title,
        "source": rss.get("source") or task["name"],
        "origin": url,
        "content": text,
        "time": doc.get("date") or rss.get("rss_time", ""),
        "author": doc.get("author") or rss.get("rss_author", ""),
        "description": doc.get("description") or rss.get("rss_description", ""),
        "section": section,
        "discovered_via": "rss" if rss else "crawl",
        "fetch_method": how,
        "content_length": len(text),
        "scraped_at": now_iso(),
    }


# ----------------------------------------------------------------------
# One worker = one website
# ----------------------------------------------------------------------

def scrape_site(task, ctx):
    log = ctx.logger
    domain, name = task["domain"], task["name"]
    method = task["method"]                  # static / dynamic / auto
    static_ok = dynamic_ok = dynamic_tries = 0
    fail_streak = 0                          # HTTP failures in a row (website blocking us?)
    net_down_since = None                    # time when connection errors started
    net_errors = 0
    net_tries = Counter()                    # how often each URL hit a connection error
    saved = 0
    queue_limit = task["max_articles"] * 5   # stop adding links when the queue is this big

    # RSS article links first, then the section pages for crawling
    queue = deque()
    for u, d in task.get("pending", []):          # links left over from the last run
        queue.append((u, d, None, False))
    for item in task["seeds"]:
        queue.append((item["url"], 0, item, False))
    for u in task["start_urls"]:
        nu = normalize_url(u)
        if nu:
            queue.append((nu, 0, None, True))
    crawling = bool(task["start_urls"])

    def fetch(url, force_dynamic=False):
        """PHASE 2: static first; browser when the site is dynamic."""
        if method == "dynamic" or force_dynamic:
            html, status = ctx.dynamic.fetch(url)
            return html, "dynamic", status
        html, status = ctx.static.fetch(url)
        return html, "static", status

    def browser_allowed():
        # In 'auto' mode use the browser only while we are still learning the site
        return (method == "auto" and ctx.dynamic.available
                and static_ok < 3 and dynamic_tries < 6)

    log.info(f"[{name}] start: {len(task['seeds'])} RSS links, {len(task['start_urls'])} start pages")

    while queue and saved < task["max_articles"] and not ctx.stop:
        url, depth, rss, is_start_page = queue.popleft()
        if not ctx.claim(url):
            continue
        if not ctx.robots.can_fetch(url):
            ctx.count("robots_blocked")
            continue

        html, how, status = fetch(url)
        time.sleep(ctx.delay)

        # static failed (403, empty...) -> try the browser while learning.
        # Not for 'error' (no connection): a browser cannot fix a dead network/website.
        if html is None and how == "static" and status != "error" and browser_allowed():
            dynamic_tries += 1
            html, how, status = fetch(url, force_dynamic=True)
        if html is None and status == "error":
            # Connection problem (internet down, DNS, timeout). This is often OUR network,
            # not the website -> wait and try again instead of giving up quickly.
            ctx.count("network_errors")
            net_errors += 1
            net_down_since = net_down_since or time.time()
            if time.time() - net_down_since > 15 * 60:
                log.warning(f"[{name}] no connection for 15 minutes -> giving up this website")
                ctx.count("websites_given_up")
                break
            net_tries[url] += 1
            if net_tries[url] <= 5:              # try this URL again later (end of queue)
                ctx.unclaim(url)
                queue.append((url, depth, rss, is_start_page))
            wait = min(60, 5 * net_errors)
            log.info(f"[{name}] connection error, waiting {wait}s: {url}")
            time.sleep(wait)
            continue
        if html is not None:
            net_down_since, net_errors = None, 0
        if html is None:
            ctx.count("fetch_failed")
            log.info(f"[{name}] fetch failed ({status}): {url}")
            fail_streak += 1
            if fail_streak >= ctx.max_fail_streak:
                log.warning(f"[{name}] {fail_streak} failures in a row -> giving up this website")
                ctx.count("websites_given_up")
                break
            continue
        fail_streak = 0

        # PHASE 1 (crawl): collect new article links from this page
        if crawling and depth < ctx.max_depth and len(queue) < queue_limit:
            links = extract_links(html, url, domain)
            if is_start_page and len(links) < 5 and how == "static" and browser_allowed():
                dynamic_tries += 1
                dhtml, _, _ = fetch(url, force_dynamic=True)
                if dhtml:
                    links = extract_links(dhtml, url, domain)
            for link in links:
                if looks_like_article(link, ctx.skip_words):
                    queue.append((link, depth + 1, None, False))

        if is_start_page:
            continue
        if rss is None and not looks_like_article(url, ctx.skip_words):
            continue

        # PHASE 3: take the article text
        row = extract_article(html, url, rss, task, how, ctx)
        if row is None and how == "static" and browser_allowed():
            dynamic_tries += 1
            dhtml, dhow, _ = fetch(url, force_dynamic=True)
            if dhtml:
                row = extract_article(dhtml, url, rss, task, dhow, ctx)

        if row is None:
            ctx.count("not_article_or_too_short")
            continue

        ctx.writer.write(row)
        ctx.count(f"method_{row['fetch_method']}")
        saved += 1
        ctx.saved_one()
        if row["fetch_method"] == "static":
            static_ok += 1
        else:
            dynamic_ok += 1
            # Static never worked but the browser does -> treat the site as dynamic
            if method == "auto" and static_ok == 0 and dynamic_ok >= 3:
                method = "dynamic"
                log.warning(f"[{name}] switched to DYNAMIC (browser) mode")

    log.info(f"[{name}] done: {saved} articles saved, {len(queue)} links left in queue")
    # Links not visited yet are returned, so the next run can continue from them
    remaining = [(u, d) for (u, d, r, start) in queue if not start and r is None]
    return name, saved, method, remaining


# ----------------------------------------------------------------------
# url_queue.csv: links found but not visited yet (for resume)
# ----------------------------------------------------------------------

def load_pending(path):
    """Read links that were found in the last run but not visited yet."""
    pending = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pending.setdefault(row["site"], []).append((row["url"], int(row["depth"])))
    return pending


def save_pending(path, site_results):
    """Save links that were found but not visited, for the next run."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["site", "url", "depth"])
        for name, _saved, _method, remaining in site_results:
            for url, depth in remaining:
                w.writerow([name, url, depth])


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------

def build_summary(config, ctx, feed_stats, site_results, started, args):
    import pandas as pd

    csv_path = project_path(config["output"]["csv_path"])
    summary = {
        "run": {
            "started_at": started,
            "finished_at": now_iso(),
            "mode": "test" if args.test else "full",
            "target_articles": ctx.target,
        },
        "rss_feeds": {
            "total": len(feed_stats),
            "working": sum(1 for f in feed_stats if f["items"] > 0),
            "failed": [f"{f['source']}/{f['section']} ({f['status']})"
                       for f in feed_stats if f["items"] == 0],
        },
        "this_run": dict(ctx.stats),
        "sites": [{"name": n, "saved_this_run": s, "final_method": m} for n, s, m, _ in site_results],
    }

    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 200:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, engine="python",
                         on_bad_lines="skip")
        lengths = pd.to_numeric(df["content_length"], errors="coerce")
        summary["dataset"] = {
            "total_articles": int(len(df)),
            "unique_urls": int(df["origin"].nunique()),
            "sources_count": int(df["source"].nunique()),
            "articles_per_source": df["source"].value_counts().to_dict(),
            "discovered_via": df["discovered_via"].value_counts().to_dict(),
            "fetch_method": df["fetch_method"].value_counts().to_dict(),
            "missing_fields": {c: int((df[c].str.strip() == "").sum())
                               for c in ["title", "content", "time", "author", "description"]},
            "content_length": {
                "min": int(lengths.min()), "median": int(lengths.median()),
                "mean": int(lengths.mean()), "max": int(lengths.max()),
            },
        }
    return summary


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="News scraper (RSS + crawling)")
    parser.add_argument("--test", action="store_true", help="small test run")
    parser.add_argument("--max-per-site", type=int, help="limit articles per website")
    parser.add_argument("--sites", help="only these sites, e.g. BBC,Independent")
    parser.add_argument("--no-selenium", action="store_true", help="do not use the browser")
    parser.add_argument("--skip-rss", action="store_true", help="do not read RSS feeds")
    args = parser.parse_args()
    if args.test and not args.max_per_site:
        args.max_per_site = 10

    config = load_config(os.path.join(SCRAPING_DIR, "config.json"))
    out = config["output"]
    logger = setup_logger(project_path(out["log_path"]))
    started = now_iso()

    csv_path = project_path(out["csv_path"])
    done_urls = load_done_urls(csv_path)
    print(f"Already in CSV: {len(done_urls)} articles (these will be skipped)")

    # PHASE 1A: RSS
    if args.skip_rss:
        rss_items, feed_stats = [], []
    else:
        print("Reading RSS feeds ...")
        rss_items, feed_stats = collect_rss_items(config, logger)
        ok = sum(1 for f in feed_stats if f["items"] > 0)
        print(f"RSS: {ok}/{len(feed_stats)} feeds working, {len(rss_items)} links found")

    tasks = build_tasks(config, rss_items, args)
    queue_path = project_path(out["url_queue_path"])
    pending = load_pending(queue_path)
    for t in tasks:
        t["pending"] = pending.get(t["name"], [])
    if pending:
        print(f"Continuing with {sum(len(v) for v in pending.values())} links from the last run")
    target = config["target_articles"]
    if args.test:
        target = min(target, len(done_urls) + sum(t["max_articles"] for t in tasks))
    workers = min(config["settings"]["parallel_workers"], len(tasks)) or 1
    print(f"Websites: {len(tasks)} | workers: {workers} | target: {target}")

    writer = CSVWriter(csv_path)
    ctx = Context(config, logger, writer, done_urls, target, args)
    site_results = []

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="w")
    futures, collected = {}, set()

    def collect(fut):
        collected.add(fut)
        try:
            site_results.append(fut.result())
        except Exception as e:
            logger.error(f"[{futures[fut]}] worker crashed: {e!r}")
            site_results.append((futures[fut], 0, "crashed", []))

    try:
        futures = {pool.submit(scrape_site, t, ctx): t["name"] for t in tasks}
        for fut in as_completed(futures):
            collect(fut)
    except KeyboardInterrupt:
        print("\nStopping ... (finishing current pages, please wait)")
        ctx.stop = True
    finally:
        ctx.stop = True
        pool.shutdown(wait=True, cancel_futures=True)
        for fut in futures:                      # workers that stopped because of Ctrl+C
            if fut not in collected and fut.done() and not fut.cancelled():
                collect(fut)
        ctx.pbar.close()
        writer.close()
        ctx.dynamic.close()
        save_pending(queue_path, site_results)
        summary = build_summary(config, ctx, feed_stats, site_results, started, args)
        save_json(project_path(out["summary_path"]), summary)
        print(f"\nSaved this run: {ctx.stats['saved_this_run']} | "
              f"Total in CSV: {summary.get('dataset', {}).get('total_articles', 0)}")
        print(f"CSV:     {csv_path}")
        print(f"Summary: {project_path(out['summary_path'])}")


if __name__ == "__main__":
    sys.exit(main())
