"""
summarizer.py - Article summarization with open-source LLMs through APIs (Step 3).

Main parts:
  RateLimiter      -> keeps each provider inside its free limits (requests + tokens per minute)
  Provider         -> sends one article to an LLM API and returns the summary
  build_prompt()   -> prepares the text we send (title + description + first N words)
  clean_summary()  -> tidies the answer and keeps at most 5 sentences
  ProgressStore    -> saves every summary at once (resume after a stop)
  run_summarization() -> many worker threads take articles from one shared queue

Every provider has its own workers, so several providers can work at the same time.
"""

import csv
import os
import queue
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone

import requests


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------
# 1. Prompt and answer cleaning
# ----------------------------------------------------------------------

def first_words(text, n):
    """Keep only the first n words. News puts the key facts first (inverted pyramid)."""
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def build_prompt(row, cfg):
    return cfg["prompt_template"].format(
        max_sentences=cfg["max_sentences"],
        title=row["title"],
        description=row["description"],
        content=first_words(row["content"], cfg["max_input_words"]),
    )


def estimate_tokens(text):
    """Rough token count (1 token is about 0.75 words). Used only for rate limiting."""
    return int(len(text.split()) * 1.4) + 50


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])")
# Words ending with "." that do NOT end a sentence (Dr. Khan, U.S. Army, Jan. 5)
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "gen", "gov", "sen", "rep",
                  "lt", "col", "capt", "sgt", "u.s", "u.k", "u.n", "e.u", "no", "vs", "inc", "ltd",
                  "co", "corp", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
                  "oct", "nov", "dec", "etc", "approx"}


def split_sentences(text):
    """Split into sentences, but not after abbreviations like 'Dr.' or 'U.S.'."""
    parts = _SENTENCE_END.split(text)
    sentences = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences:
            last_word = sentences[-1].split()[-1].rstrip(".").lower()
            if last_word in _ABBREVIATIONS or len(last_word) == 1:
                sentences[-1] += " " + part          # it was not a real sentence end
                continue
        sentences.append(part)
    return sentences


def clean_summary(text, max_sentences):
    """
    Tidy the model's answer:
      - remove 'Summary:' labels, markdown (** #) and bullet points
      - join everything into one paragraph
      - keep at most max_sentences sentences (PRD: no more than five)
    """
    text = (text or "").strip()
    text = re.sub(r"<(think|thought|thinking)>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"[*#`]+", "", text)                      # markdown first: **Summary:** -> Summary:
    text = re.sub(r"^\s*(here is|here's)[^:\n]*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*summary\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[-•]\s*", "", text, flags=re.MULTILINE)
    text = " ".join(text.split())
    sentences = split_sentences(text)
    return " ".join(sentences[:max_sentences]), min(len(sentences), max_sentences)


# ----------------------------------------------------------------------
# 2. Rate limiter
# ----------------------------------------------------------------------

class RateLimiter:
    """
    Remembers the requests/tokens of the last 60 seconds.
    wait(tokens) sleeps until one more request fits into the limits.
    """

    def __init__(self, requests_per_minute, tokens_per_minute):
        self.rpm = requests_per_minute
        self.tpm = tokens_per_minute
        self.min_gap = 60.0 / requests_per_minute      # e.g. 60 rpm -> 1 request per second
        self.history = deque()                          # (time, tokens)
        self.last_start = 0.0
        self.lock = threading.Lock()

    def wait(self, tokens):
        while True:
            with self.lock:
                now = time.time()
                while self.history and now - self.history[0][0] > 60:
                    self.history.popleft()
                used_tokens = sum(t for _, t in self.history)
                gap_ok = now - self.last_start >= self.min_gap
                rpm_ok = len(self.history) < self.rpm
                tpm_ok = used_tokens + tokens <= self.tpm
                if gap_ok and rpm_ok and tpm_ok:
                    self.history.append((now, tokens))
                    self.last_start = now
                    return
            time.sleep(0.2)

    def pause(self, seconds):
        """After a 429 'too many requests' answer: nobody from this provider sends for a while."""
        with self.lock:
            self.last_start = time.time() + seconds - self.min_gap


# ----------------------------------------------------------------------
# 3. One API provider
# ----------------------------------------------------------------------

class QuotaExhausted(Exception):
    pass


class TemporaryError(Exception):
    """Server busy (429 / 500 / 503): try the same article again later, it is not its fault."""
    pass


class Provider:
    """
    Talks to one OpenAI-compatible chat API (here: OpenRouter).
    The API key is read from .env through an environment variable - never written in code.
    """

    def __init__(self, pcfg, scfg, logger):
        self.name = pcfg["name"]
        self.model = pcfg["model"]
        self.url = pcfg["url"]
        self.key = os.getenv(pcfg["api_key_env"], "")
        self.parallel = pcfg["parallel_requests"]
        self.daily_limit = pcfg.get("requests_per_day", 0)
        self.limiter = RateLimiter(pcfg["requests_per_minute"], pcfg["tokens_per_minute"])
        self.timeout = scfg["request_timeout_seconds"]
        # a provider may set its own answer length, otherwise the global value is used
        self.max_tokens = pcfg.get("max_output_tokens", scfg["max_output_tokens"])
        self.scfg = scfg
        self.log = logger
        self.extra = pcfg.get("extra", {})
        self.session = requests.Session()
        self.active = bool(self.key)
        self.busy_streak = 0
        self.bad_requests = 0
        self.sent = 0
        self.ok = 0
        self.errors = 0
        self.tokens_used = 0
        self.lock = threading.Lock()
        if not self.key:
            logger.error(f"[{self.name}] {pcfg['api_key_env']} not found in .env -> provider OFF")

    def summarize(self, prompt):
        """
        Returns (summary_text, tokens_used).
        Raises QuotaExhausted on daily limit, RuntimeError on other failures.
        """
        if self.daily_limit and self.sent >= self.daily_limit:
            raise QuotaExhausted("daily request limit reached")
        # tokens-per-minute is checked on the prompt size (input tokens)
        self.limiter.wait(estimate_tokens(prompt))
        with self.lock:
            self.sent += 1
        try:
            r = self._post_openai(prompt)
        except requests.RequestException as e:
            raise TemporaryError(f"network: {type(e).__name__}")

        if r.status_code in (429, 500, 502, 503, 504):
            with self.lock:
                self.busy_streak += 1
                streak = self.busy_streak
            text = r.text.lower()
            if r.status_code == 429 and ("per day" in text or "perday" in text or "daily" in text):
                raise QuotaExhausted("429 daily quota")
            if streak >= 60:
                self.active = False
                self.log.error(f"[{self.name}] busy/limited 60 times in a row -> provider OFF for this run")
            wait = min(30, 3 * streak)                  # short pauses: 503 'high demand' clears fast
            self.limiter.pause(wait)
            raise TemporaryError(f"HTTP {r.status_code} busy (pause {wait}s)")
        if r.status_code == 402:
            self.active = False
            self.log.error(f"[{self.name}] HTTP 402: plan/billing not active for this API key -> "
                           f"provider OFF. Answer: {r.text[:200]}")
            raise RuntimeError("billing 402")
        if r.status_code in (401, 403):
            self.active = False
            self.log.error(f"[{self.name}] HTTP {r.status_code}: API key rejected -> provider OFF. "
                           f"Answer: {r.text[:200]}")
            raise RuntimeError(f"auth {r.status_code}")
        if r.status_code in (400, 404) and "model" in r.text.lower():
            self.active = False
            self.log.error(f"[{self.name}] model '{self.model}' not available -> provider OFF. "
                           f"Answer: {r.text[:200]}")
            raise RuntimeError(f"model {r.status_code}")
        if r.status_code == 400:
            with self.lock:
                self.bad_requests += 1
                if self.bad_requests >= 5:
                    self.active = False
                    self.log.error(f"[{self.name}] 5 'bad request' answers -> provider OFF. "
                                   f"Check model/settings in config.json. Answer: {r.text[:300]}")
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")

        with self.lock:
            self.busy_streak = 0
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        tokens = (data.get("usage") or {}).get("total_tokens", 0)
        return text, tokens

    def _post_openai(self, prompt):
        """OpenAI-compatible chat format (used by OpenRouter and most LLM APIs)."""
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.scfg["temperature"],
            "max_tokens": self.max_tokens,
            **self.extra,
        }
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        return self.session.post(self.url, json=body, headers=headers, timeout=self.timeout)

# ----------------------------------------------------------------------
# 4. Saving progress (resume)
# ----------------------------------------------------------------------

PROGRESS_COLUMNS = ["id", "summary", "summary_sentences", "summary_words",
                    "provider", "model", "input_words", "tokens", "created_at"]


class ProgressStore:
    """Appends each finished summary to a CSV at once; on restart, finished ids are skipped."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.done = set()
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "r", encoding="utf-8", newline="") as f:
                self.done = {row["id"] for row in csv.DictReader(f)}
        new_file = not self.done and not (os.path.exists(path) and os.path.getsize(path) > 0)
        self.file = open(path, "a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=PROGRESS_COLUMNS)
        if new_file:
            self.writer.writeheader()
            self.file.flush()

    def save(self, row):
        with self.lock:
            self.writer.writerow(row)
            self.file.flush()
            self.done.add(row["id"])

    def close(self):
        self.file.close()


# ----------------------------------------------------------------------
# 5. Workers
# ----------------------------------------------------------------------

def run_summarization(articles, providers, store, scfg, logger, pbar, stop_event):
    """
    articles: list of dict rows still without a summary.
    Every provider starts 'parallel_requests' worker threads. All workers take
    articles from the same queue -> a faster provider simply does more work.
    Returns list of failed (id, reason).
    """
    work = queue.Queue()
    for a in articles:
        work.put((a, 0))                            # (article, attempts so far)
    failed = []
    failed_lock = threading.Lock()

    def worker(p):
        while not stop_event.is_set() and p.active:
            try:
                article, attempts = work.get(timeout=2)
            except queue.Empty:
                return
            prompt = build_prompt(article, scfg)
            try:
                raw, tokens = p.summarize(prompt)
                summary, n_sent = clean_summary(raw, scfg["max_sentences"])
                if len(summary) < scfg["min_summary_chars"]:
                    raise RuntimeError("empty or too short answer")
            except TemporaryError as e:
                logger.info(f"[{p.name}] temporary: {e} -> article back in queue")
                work.put((article, attempts))           # same attempts: not the article's fault
                continue
            except QuotaExhausted as e:
                p.active = False
                logger.warning(f"[{p.name}] {e} -> provider stops for today")
                work.put((article, attempts))       # give the article to another provider
                return
            except Exception as e:
                p.errors += 1
                if not p.active:                        # provider switched off (key/plan/model)
                    work.put((article, attempts))       # -> article goes back for other providers
                    return
                attempts += 1
                if attempts >= scfg["max_attempts_per_article"]:
                    with failed_lock:
                        failed.append({"id": article["id"], "reason": str(e)[:200]})
                    logger.warning(f"[{p.name}] gave up on {article['id']}: {e}")
                else:
                    logger.info(f"[{p.name}] retry later ({attempts}) {article['id']}: {e}")
                    work.put((article, attempts))
                    time.sleep(min(30, 2 ** attempts))
                continue
            p.ok += 1
            p.tokens_used += tokens
            store.save({
                "id": article["id"], "summary": summary, "summary_sentences": n_sent,
                "summary_words": len(summary.split()), "provider": p.name, "model": p.model,
                "input_words": min(len(article["content"].split()), scfg["max_input_words"]),
                "tokens": tokens, "created_at": now_iso(),
            })
            pbar.update(1)

    threads = []
    for p in providers:
        if not p.active:
            continue
        for i in range(p.parallel):
            t = threading.Thread(target=worker, args=(p,), name=f"{p.name}-{i}", daemon=True)
            t.start()
            threads.append(t)

    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            if not any(p.active for p in providers):
                logger.error("All providers are OFF (quota / key / model problem). Stopping.")
                break
    except KeyboardInterrupt:
        logger.warning("Ctrl+C -> finishing requests in progress, please wait ...")
        stop_event.set()
        for t in threads:
            t.join(timeout=70)

    remaining = work.qsize()
    return failed, remaining
