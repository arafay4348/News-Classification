"""
request_scraper.py - Download web pages with the 'requests' library (STATIC pages).

Static page = the server sends the full HTML at once, no JavaScript needed.
This is fast (about 0.5 s per page), so we always try it first.

Some websites block one User-Agent but allow another (e.g. Guardian gave 403
to the long Chrome string but 200 to plain 'Mozilla/5.0'). So we keep a list
of User-Agents: on 403 we try the next one, and remember what works per website.
"""

import threading
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RequestScraper:
    def __init__(self, user_agents, timeout=10, max_retries=2):
        self.user_agents = user_agents
        self.timeout = timeout
        self.session = requests.Session()          # re-uses connections = faster
        self.session.headers.update({
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
        # Automatic retry for temporary problems (server busy, network glitch).
        # Kept small on purpose: a dead website should fail fast, not block a worker.
        retry = Retry(
            total=max_retries, connect=1, read=1, status=max_retries,
            backoff_factor=0.5,                     # wait 0.5s, 1s between tries
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=60, pool_maxsize=60)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        self._best_ua = {}                          # website -> index of the UA that works
        self._lock = threading.Lock()

    def fetch(self, url):
        """
        Returns (html, status).
        html is None when the page could not be downloaded or is not HTML.
        status: 200, an HTTP code like 403, 'error' (no connection) or 'not_html'.
        """
        site = urlparse(url).netloc
        with self._lock:
            start = self._best_ua.get(site, 0)
        status = None
        for i in range(start, len(self.user_agents)):
            try:
                r = self.session.get(url, timeout=self.timeout, allow_redirects=True,
                                     headers={"User-Agent": self.user_agents[i]})
            except requests.RequestException:
                return None, "error"                # network problem: other UA won't help
            status = r.status_code
            if status in (401, 403):                # blocked -> try the next User-Agent
                continue
            if status != 200:
                return None, status
            if "html" not in r.headers.get("Content-Type", "").lower():
                return None, "not_html"
            with self._lock:
                self._best_ua[site] = i
            r.encoding = r.encoding or r.apparent_encoding     # fixes broken characters
            return r.text, 200
        return None, status
