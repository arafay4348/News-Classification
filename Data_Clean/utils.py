"""
utils.py - Helper functions for the data cleaning step.

Every function here does ONE small job on text, URLs or dates.
main.py uses them one after another to clean the whole dataset.
"""

import hashlib
import html
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from datetime import date, datetime, timezone
from urllib.parse import urlparse

import ftfy


# ----------------------------------------------------------------------
# 1. Config, logging, saving
# ----------------------------------------------------------------------

def load_config(path):
    """Read the cleaning config.json into a Python dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_logger(log_path):
    """Write every step to cleaning.log and also show it on the screen."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("cleaner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    for handler in (logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def save_json(path, data):
    """Save a dictionary as a nicely formatted JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# 2. Text fixing
# ----------------------------------------------------------------------

# Signs of "mojibake" (broken characters), e.g. â€™ instead of ’
_MOJIBAKE = re.compile("[ÃÂâ][\u0080-ÿ‘-›€]")
_HTML_TAG = re.compile(r"<[^>]{1,200}>")
_SPACES = re.compile(r"[ \t ]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def has_mojibake(text):
    return bool(_MOJIBAKE.search(text or ""))


def has_html(text):
    return bool(_HTML_TAG.search(text or ""))


def fix_text(text):
    """
    Clean ONE piece of text:
      1. &amp; &quot; ...  ->  &  "        (html.unescape)
      2. broken characters â€™ -> ’       (ftfy, only if needed = faster)
      3. remove leftover HTML tags <p> <br>
      4. Unicode standard form (NFKC), e.g. full-width letters -> normal
      5. many spaces -> one space, max one empty line between paragraphs
    """
    if not text:
        return ""
    text = html.unescape(text)
    if has_mojibake(text):
        text = ftfy.fix_text(text)
    text = _HTML_TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    lines = [_SPACES.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def fix_one_line(text):
    """Like fix_text, but the result is one line (for title, author, description)."""
    return _SPACES.sub(" ", fix_text(text).replace("\n", " ")).strip()


# ----------------------------------------------------------------------
# 3. Boilerplate (lines repeated in many articles)
# ----------------------------------------------------------------------

def find_boilerplate_lines(contents, min_repeats, max_line_chars):
    """
    Count in how many DIFFERENT articles each line appears.
    A short line found in min_repeats+ articles is website junk,
    e.g. "Already a member? Log in" or "Cite This Page:".
    Returns (set_of_lines, Counter) .
    """
    counter = Counter()
    for text in contents:
        lines = {line.strip() for line in text.split("\n")}
        counter.update(line for line in lines if line and len(line) <= max_line_chars)
    boilerplate = {line for line, n in counter.items() if n >= min_repeats}
    return boilerplate, counter


def remove_boilerplate(text, boilerplate):
    """Remove every boilerplate line from one article."""
    kept = [line for line in text.split("\n") if line.strip() not in boilerplate]
    return _MANY_NEWLINES.sub("\n\n", "\n".join(kept)).strip()


# ----------------------------------------------------------------------
# 4. Checks
# ----------------------------------------------------------------------

def is_valid_url(url):
    """A valid article URL starts with http/https and has a website name."""
    try:
        p = urlparse(url)
    except ValueError:
        return False
    return p.scheme in ("http", "https") and "." in p.netloc


def non_english_ratio(text):
    """
    Share of letters that are not basic Latin (a-z, A-Z).
    English text -> about 0.0; Urdu/Arabic/Chinese text -> close to 1.0.
    Only the first 3000 characters are checked (enough, and fast).
    """
    letters = [ch for ch in text[:3000] if ch.isalpha()]
    if not letters:
        return 1.0
    return sum(1 for ch in letters if ord(ch) > 127) / len(letters)


def word_count(text):
    return len(text.split())


# ----------------------------------------------------------------------
# 5. Dates
# ----------------------------------------------------------------------

_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S",
                 "%a, %d %b %Y %H:%M:%S %Z", "%a, %d %b %Y %H:%M:%S %z", "%d %B %Y")


def clean_date(value, min_year):
    """
    Turn any date text into one standard form: YYYY-MM-DD.
    Returns "" if the date cannot be read, is before min_year or is in the future.
    """
    value = (value or "").strip()
    if not value:
        return ""
    for fmt in _DATE_FORMATS:
        try:
            d = datetime.strptime(value, fmt).date()
            break
        except ValueError:
            continue
    else:
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", value)     # e.g. 2026-11-26T10:00...
        if not m:
            return ""
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return ""
    if d.year < min_year or d > date.today():
        return ""
    return d.isoformat()


# ----------------------------------------------------------------------
# 6. Duplicates and missing values
# ----------------------------------------------------------------------

def title_key(title):
    """'Pakistan WINS the match!' -> 'pakistan wins the match' (for finding same titles)."""
    return re.sub(r"\W+", " ", title.lower()).strip()


def content_fingerprint(text, n_chars):
    """Short 'fingerprint' of the first n_chars of the article (same start = same article)."""
    start = re.sub(r"\s+", " ", text[:n_chars]).strip().lower()
    return hashlib.md5(start.encode("utf-8")).hexdigest()


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def first_sentences(text, n):
    """First n sentences of the article (used when 'description' is empty)."""
    flat = " ".join(text.split())
    sentences = _SENTENCE_END.split(flat)
    return " ".join(sentences[:n]).strip()