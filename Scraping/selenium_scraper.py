"""
selenium_scraper.py - Download web pages with a real Chrome browser (DYNAMIC pages).

Dynamic page = the article text is loaded by JavaScript after the page opens.
'requests' only gets the empty shell, so we need a real browser.
This is slow (3-5 s per page), so we use it only when static fails.

We keep a small POOL of browsers (e.g. 3). A worker takes a free browser,
uses it, and gives it back. So 3 dynamic pages can load at the same time.

Selenium 4.6+ downloads the right ChromeDriver by itself (Selenium Manager).
Google Chrome must be installed on the computer.
"""

import os
import queue
import time

os.environ.setdefault("SE_AVOID_STATS", "true")     # stop Selenium Manager usage stats

from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.chrome.options import Options


class _Browser:
    """One headless Chrome."""

    def __init__(self, user_agent, timeout):
        self.user_agent = user_agent
        self.timeout = timeout
        self.driver = None
        self.pages = 0

    def start(self):
        opts = Options()
        opts.add_argument("--headless=new")          # no window opens
        opts.add_argument("--disable-gpu")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--blink-settings=imagesEnabled=false")   # no images = faster
        opts.add_argument("--log-level=3")
        opts.add_argument(f"--user-agent={self.user_agent}")
        opts.page_load_strategy = "eager"            # don't wait for ads/images
        self.driver = webdriver.Chrome(options=opts)
        self.driver.set_page_load_timeout(self.timeout)
        self.pages = 0

    def quit(self):
        if self.driver is not None:
            try:
                self.driver.quit()
            except Exception:
                pass
            self.driver = None


class SeleniumScraper:
    def __init__(self, user_agent, browsers=3, timeout=20, wait_seconds=2.0, logger=None):
        self.wait_seconds = wait_seconds
        self.logger = logger
        self.available = True
        self._all = [_Browser(user_agent, timeout) for _ in range(browsers)]
        self._free = queue.Queue()
        for b in self._all:
            self._free.put(b)

    def fetch(self, url):
        """Returns (html, status). html is None on failure."""
        if not self.available:
            return None, "selenium_off"
        b = self._free.get()                         # wait for a free browser
        try:
            if b.driver is None:
                b.start()
            if b.pages >= 200:                        # restart to free memory
                b.quit()
                b.start()
            try:
                b.driver.get(url)
            except TimeoutException:
                pass                                  # page slow: use what has loaded so far
            time.sleep(self.wait_seconds)             # let JavaScript load the text
            b.pages += 1
            html = b.driver.page_source
            if not html or len(html) < 1000:
                return None, "selenium_empty"
            return html, 200
        except WebDriverException as e:
            msg = str(e).splitlines()[0][:150]
            if self.logger:
                self.logger.warning(f"Selenium failed on {url}: {msg}")
            if b.driver is None:                      # Chrome could not start at all
                self.available = False
                if self.logger:
                    self.logger.error("Chrome could not start. Dynamic scraping is OFF for this run.")
            else:
                b.quit()                              # broken browser -> fresh one next time
            return None, "selenium_error"
        finally:
            self._free.put(b)

    def close(self):
        for b in self._all:
            b.quit()