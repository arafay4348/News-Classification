"""
utils.py - Common helper functions for the scraping module.

Everything that more than one file needs lives here:
  - reading the config file
  - setting up the log file
  - cleaning URLs and making article ids
  - checking robots.txt
  - finding links on a page and deciding if a link looks like an article
  - saving articles to CSV safely (many workers write at the same time)
  - saving the summary.json file
"""

import csv
import hashlib
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from urllib import robotparser
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


# ----------------------------------------------------------------------
# 1. Config and logging
# ----------------------------------------------------------------------

def load_config(path):
    """Read the JSON config file and return it as a Python dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_logger(log_path):
    """
    Create a logger that writes to a file AND shows important lines on screen.
    The file keeps every detail (INFO). The screen shows only WARNING/ERROR
    so the progress bar stays clean.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("scraper")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(threadName)s | %(message)s")

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    screen_handler = logging.StreamHandler()
    screen_handler.setLevel(logging.WARNING)
    screen_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(screen_handler)
    return logger


def now_iso():
    """Current time as text, e.g. 2026-11-26T20:15:03+00:00 (UTC)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# 2. URL helpers
# ----------------------------------------------------------------------

def normalize_url(url):
    """
    Make one standard form of a URL so duplicates can be found.
    - removes #fragment and ?query (tracking parts like ?utm_source=...)
    - lowercases the domain
    - removes the trailing slash
    """
    try:
        p = urlparse(url.strip())
    except Exception:
        return None
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme, p.netloc.lower(), path, "", "", ""))


def get_domain(url):
    """'https://www.bbc.com/news/x' -> 'bbc.com'  (without 'www.')"""
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def same_site(url, domain):
    """True if url belongs to domain (sub-domains count too)."""
    d = get_domain(url)
    return d == domain or d.endswith("." + domain)


def make_id(url):
    """Short unique id for an article, made from its URL (same URL = same id)."""
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


# Files that are never articles
_BAD_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".pdf",
                   ".mp3", ".mp4", ".zip", ".xml", ".rss", ".css", ".js", ".json")


def looks_like_article(url, skip_words):
    """
    Guess if a URL is a news article (not a menu/tag/video page).
    Rules (simple but they work on most news sites):
      1. no 'skip word' in the URL (tag, author, video, login ...)
      2. not a file like .jpg / .pdf
      3. the path has a long 'slug' (many words joined with -)
         OR a long number (article id) OR a date like /2026/11/26/
    """
    u = url.lower()
    if any(w in u for w in skip_words):
        return False
    path = urlparse(u).path
    if path.endswith(_BAD_EXTENSIONS):
        return False

    parts = [p for p in path.split("/") if p]
    if not parts:
        return False

    # many sites put articles under /articles/... /article/... /story/...
    if any(p in ("articles", "article", "story", "stories") for p in parts[:-1]):
        return True

    last = parts[-1]
    long_slug = last.count("-") >= 3            # e.g. pakistan-wins-the-cricket-match
    has_id = re.search(r"\d{5,}", path) is not None      # e.g. /news/world-12345678
    has_date = re.search(r"/20\d\d/\d{1,2}/", path) is not None  # e.g. /2026/11/26/
    return long_slug or has_id or has_date


def extract_links(html, page_url, domain):
    """
    Find all <a href="..."> links on a page.
    Returns only links of the same website, in normalized form.
    """
    links = set()
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        return links
    for a in soup.find_all("a", href=True):
        full = urljoin(page_url, a["href"])        # make relative links full
        norm = normalize_url(full)
        if norm and same_site(norm, domain):
            links.add(norm)
    return links


# ----------------------------------------------------------------------
# 3. robots.txt checker
# ----------------------------------------------------------------------

class RobotsChecker:
    """
    Reads each website's robots.txt once and remembers it (cache).
    can_fetch(url) tells us if the website allows us to visit that URL.
    """

    def __init__(self, user_agent, timeout=10, enabled=True):
        self.user_agent = user_agent
        self.timeout = timeout
        self.enabled = enabled
        self._cache = {}
        self._lock = threading.Lock()

    def _load(self, url):
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        rp = robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", timeout=self.timeout,
                             headers={"User-Agent": self.user_agent})
            if r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                rp.parse([])          # no robots.txt -> everything allowed
        except requests.RequestException:
            rp.parse([])              # could not read it -> treat as allowed
        return rp

    def can_fetch(self, url):
        if not self.enabled:
            return True
        key = urlparse(url).netloc
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._load(url)
            rp = self._cache[key]
        return rp.can_fetch(self.user_agent, url)


# ----------------------------------------------------------------------
# 4. Saving data
# ----------------------------------------------------------------------

# Columns of scrapped_data.csv. The first 7 are the fields the PRD asks for.
CSV_COLUMNS = [
    "id", "title", "source", "origin", "content", "time", "author", "description",
    "section", "discovered_via", "fetch_method", "content_length", "scraped_at",
]


class CSVWriter:
    """
    Writes article rows to the CSV file.
    Many workers run at the same time, so a Lock makes sure only one
    writes at a time (otherwise lines get mixed up).
    Each row is written and flushed at once -> if the program stops,
    nothing already scraped is lost.
    """

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        self._file = open(path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if new_file:
            self._writer.writeheader()
            self._file.flush()

    def write(self, row):
        with self._lock:
            self._writer.writerow(row)
            self._file.flush()

    def close(self):
        self._file.close()


def load_done_urls(csv_path):
    """
    RESUME support: read URLs that are already in the CSV,
    so a second run does not scrape them again.
    """
    done = set()
    if not os.path.exists(csv_path):
        return done
    csv.field_size_limit(10_000_000)    # article text can be very long
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("origin"):
                done.add(row["origin"])
    return done


def save_json(path, data):
    """Save a Python dictionary as a nicely formatted JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)