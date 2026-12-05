"""Large-scale multi-source news crawler (the ``--news --crawl`` pipeline).

Fetches up to 100k+ article records from many news websites concurrently
(threads), with:

  * seed discovery: RSS feeds (auto-discovered or explicit), Google News RSS
    fallback, and BFS link crawling (``crawl_depth``) for feed-thin sites
  * per-source and global target limits, thread-safe global deduplication
  * polite per-host delay (``crawl_delay``) and retries
  * static (requests / curl_cffi impersonation) fetching with Playwright
    fallback (headless, optionally CAPTCHA-assisted) for defended pages
  * incremental CSV checkpointing + ``--resume`` support
  * final export via the standard exporters (csv/json/xlsx/sqlite)

CLI usage::

    supescrapper --news --crawl \
        --sources https://bbc.com/news https://cnn.com \
        --max-articles 100000 --crawl-concurrency 10 --crawl-depth 2 \
        --export csv -o news_articles.csv
"""
from __future__ import annotations

import atexit
import asyncio
import base64
import csv as _csv
import gzip
import hashlib
import json
import logging
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urljoin, urlparse

import requests

from . import config
from .fetcher import fetch_static
from .frontier import Frontier
from .parser import is_xml, parse
from .schema import NEWS_SCHEMA, extract_ld_json, get_schema

if TYPE_CHECKING:
    from bs4 import BeautifulSoup
    from rich.console import Console

try:
    from playwright.sync_api import sync_playwright

    PLAYWRIGHT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    sync_playwright = None
    PLAYWRIGHT_AVAILABLE = False

_log = logging.getLogger("supescrapper.news")

# Output column order
CSV_FIELDS = [
    "source_name",
    "website_url",
    "article_url",
    "article_id",
    "title",
    "description",
    "author",
    "time_published",
    "scraped_at",
    "source_urls",
    "method",
]

_SKIP_LINK_PATTERNS = (
    "/tag/", "/topic/", "/author/", "/section/", "/category/", "/search",
    "/video/", "/live/", "/gallery/", "/audio/", "/podcast/", "/interview/",
    # archive/index pages (not articles)
    "/content-index/", "/pages/content-index/", "/archive/", "/index/", "/sitemap/",
    "/year/", "/month/", "/day/", "/date/",
    # image/media asset endpoints (not articles; expensive PW fallbacks)
    "/api/v1/images/", "/resizer/", "/stellar/", "/media-assets/",
)
_STATIC_EXTS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".pdf", ".zip",
    ".css", ".js", ".mp3",
)
_SEED_CAP_PER_SOURCE = 1000
_SEED_ROUND_WANT = 400
_GN_WINDOWS = ("7d", "14d", "30d")
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _host_of(url: str) -> str:
    return urlparse(url).netloc or url


def _same_site(url: str, base_url: str) -> bool:
    return _host_of(url).replace("www.", "") == _host_of(base_url).replace("www.", "")


def _is_google_news_url(url: str) -> bool:
    return "news.google.com" in (url or "")


def _looks_like_feed(url: str) -> bool:
    """Heuristic: does the URL itself point at an RSS/Atom feed?"""
    if _is_google_news_url(url):
        return True
    path = urlparse(url).path.lower()
    if path.endswith((".xml", ".rss", ".atom")):
        return True
    return path.rstrip("/").endswith(("/rss", "/feed", "/feeds", "/rss.xml"))


# Curated feeds for outlets whose RSS lives on another domain or at a
# non-discoverable path (link rel=alternate + same-domain probes miss these).
KNOWN_FEEDS: dict[str, tuple[str, ...]] = {
    "bbc.com": ("http://feeds.bbci.co.uk/news/rss.xml", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    "cnn.com": ("http://rss.cnn.com/rss/edition.rss",),
    "theguardian.com": ("https://www.theguardian.com/international/rss",),
    "aljazeera.com": ("https://www.aljazeera.com/xml/rss/all.xml",),
    "npr.org": ("https://feeds.npr.org/1001/rss.xml",),
    "techcrunch.com": ("https://techcrunch.com/feed/",),
    "cnbc.com": ("https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",),
}


def _normalize_url_key(url: str) -> str:
    url = (url or "").strip()
    if url.startswith("//"):
        url = "https:" + url
    parsed = urlparse(url)
    if not parsed.scheme:
        url = "https://" + url
        parsed = urlparse(url)
    # Canonicalize: lowercase host, strip www., unify scheme to https
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    # Strip AMP variants
    path = parsed.path
    if path.endswith("/amp") or path.endswith("/amp/"):
        path = path[:-4].rstrip("/")
    path = path.rstrip("/")
    # Drop tracking query params
    query = parsed.query
    if query:
        from urllib.parse import parse_qs, urlencode
        params = parse_qs(query, keep_blank_values=True)
        drop = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
                "fbclid", "gclid", "ref", "mc_cid", "mc_eid"}
        filtered = {k: v for k, v in params.items() if k.lower() not in drop}
        query = urlencode(filtered, doseq=True) if filtered else ""
    # Drop fragments
    key = f"{host}{path}"
    return f"{key}?{query}" if query else key


_PUBLIC_SUFFIX_2ND = {"co", "com", "org", "net", "gov", "ac", "edu"}


def _site_core(url: str) -> str:
    """Registrable-domain core of a URL (bbc.com / www.bbc.co.uk -> "bbc").

    Used to keep one source's articles together across its host aliases
    (.com / .co.uk twins, feeds.* subdomains) while rejecting syndicated or
    unrelated hosts that feeds and Google News queries occasionally contain.
    """
    host = _host_of(url).lower().split("@")[-1].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = [p for p in host.split(".") if p]
    if not parts:
        return ""
    if len(parts) >= 3 and parts[-2] in _PUBLIC_SUFFIX_2ND:
        return parts[-3]
    return parts[-2] if len(parts) >= 2 else parts[0]


def _unique_links(links: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for link in links:
        key = _normalize_url_key(link)
        if key in seen:
            continue
        seen.add(key)
        out.append(link)
    return out


# ── thread-safe dedup ───────────────────────────────────────────────────────
class _Dedup:
    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def add(self, url: str) -> bool:
        key = _normalize_url_key(url)
        with self._lock:
            if key in self._seen:
                return False
            self._seen.add(key)
            return True

    def contains(self, url: str) -> bool:
        return _normalize_url_key(url) in self._seen

    def bulk_add(self, keys: Any) -> None:
        with self._lock:
            for key in keys:
                self._seen.add(_normalize_url_key(key))

    def as_list(self) -> list[str]:
        with self._lock:
            return list(self._seen)

    def __len__(self) -> int:
        with self._lock:
            return len(self._seen)


# ── per-host politeness throttle ───────────────────────────────────────────
class _HostThrottle:
    """Schedules each caller its own reservation slot per host (monotone queue)."""

    def __init__(self, delay: float) -> None:
        self._delay = max(0.0, delay)
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def _delay_for(self, host: str) -> float:
        if "news.google.com" in host:
            # Google News is the intermediary fallback feed — keep pacing light
            return min(self._delay, 0.2)
        return self._delay

    def wait(self, url: str) -> None:
        host = _host_of(url)
        delay = self._delay_for(host)
        if delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next.get(host, 0.0))
            self._next[host] = slot + delay
        sleep_for = slot - now
        if sleep_for > 0:
            time.sleep(sleep_for)


# ── progress tracking / live display ───────────────────────────────────────
class ProgressTracker:
    """Token bucket with AIMD rate adjustment (0.5 - 3 req/s per host)."""

    def __init__(self, rate: float = 1.5, min_rate: float = 0.5, max_rate: float = 3.0):
        self._rate = rate
        self._min_rate = min_rate
        self._max_rate = max_rate
        self._tokens = rate
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_for = (1.0 - self._tokens) / self._rate
            await asyncio.sleep(wait_for)

    def success(self) -> None:
        """AIMD: ramp up after clean requests."""
        async def _ramp():
            async with self._lock:
                self._rate = min(self._max_rate, self._rate * 1.1 + 0.05)
        asyncio.create_task(_ramp())

    def backoff(self, retry_after: float | None = None) -> None:
        """AIMD: back off on 429/503, honor Retry-After."""
        async def _backoff():
            async with self._lock:
                self._rate = max(self._min_rate, self._rate * 0.5)
        asyncio.create_task(_backoff())

    @property
    def rate(self) -> float:
        return self._rate


# ── async session manager: one keep-alive curl_cffi session per host ─────────
class _AsyncSessionManager:
    """Manages one curl_cffi AsyncSession per host for keep-alive connection reuse."""

    def __init__(self, impersonate: str = "chrome124"):
        self._impersonate = impersonate
        self._sessions: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()

    async def _get_lock(self, host: str) -> asyncio.Lock:
        async with self._global_lock:
            if host not in self._locks:
                self._locks[host] = asyncio.Lock()
            return self._locks[host]

    async def get_session(self, host: str) -> Any:
        lock = await self._get_lock(host)
        async with lock:
            if host in self._sessions:
                return self._sessions[host]
            try:
                from curl_cffi.requests import AsyncSession
            except ImportError as exc:
                raise ImportError(
                    "curl_cffi is required for async impersonation fetching. "
                    "Install it: pip install supescrapper[impersonate]"
                ) from exc
            session = AsyncSession(impersonate=self._impersonate)
            self._sessions[host] = session
            return session

    async def close_all(self) -> None:
        async with self._global_lock:
            for session in self._sessions.values():
                try:
                    await session.close()
                except Exception:
                    pass
            self._sessions.clear()


# ── token bucket rate limiter (Phase 1-B) ────────────────────────────────────
class _TokenBucket:
    """Token bucket with AIMD rate adjustment (0.5 - 3 req/s per host)."""

    def __init__(self, rate: float = 1.5, min_rate: float = 0.5, max_rate: float = 3.0):
        self._rate = rate
        self._min_rate = min_rate
        self._max_rate = max_rate
        self._tokens = rate
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self._rate, self._tokens + elapsed * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_for = (1.0 - self._tokens) / self._rate
            await asyncio.sleep(wait_for)

    def success(self) -> None:
        async def _ramp():
            async with self._lock:
                self._rate = min(self._max_rate, self._rate * 1.1 + 0.05)
        asyncio.create_task(_ramp())

    def backoff(self, retry_after: float | None = None) -> None:
        async def _backoff():
            async with self._lock:
                self._rate = max(self._min_rate, self._rate * 0.5)
        asyncio.create_task(_backoff())

    @property
    def rate(self) -> float:
        return self._rate


# ── circuit breaker (Phase 1-D) ─────────────────────────────────────────────
class _Deadline:
    """Time budget for a discovery operation."""

    def __init__(self, seconds: float):
        self._deadline = time.monotonic() + seconds

    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def expired(self) -> bool:
        return time.monotonic() >= self._deadline

    def clamp_timeout(self, timeout: float) -> float:
        return min(timeout, max(0.1, self.remaining()))
class _CircuitBreaker:
    """Per-domain circuit breaker: sliding window of 20 results, trip at >=40% blocked."""
    """Per-domain circuit breaker: sliding window of 20 results, trip at >=40% blocked."""

    def __init__(self, threshold: float = 0.4, window: int = 20, open_seconds: float = 600.0):
        self._threshold = threshold
        self._window = window
        self._open_seconds = open_seconds
        self._results: dict[str, list[bool]] = {}
        self._open_until: dict[str, float] = {}
        self._trips: dict[str, int] = {}
        self._lane_a_only: set[str] = set()
        self._lock = threading.Lock()

    def record(self, host: str, blocked: bool) -> None:
        with self._lock:
            self._results.setdefault(host, []).append(blocked)
            if len(self._results[host]) > self._window:
                self._results[host] = self._results[host][-self._window:]
            results = self._results[host]
            if len(results) >= self._window:
                blocked_rate = sum(results) / len(results)
                if blocked_rate >= self._threshold:
                    self._open_until[host] = time.monotonic() + self._open_seconds
                    self._trips[host] = self._trips.get(host, 0) + 1
                    if self._trips[host] >= 3:
                        self._lane_a_only.add(host)

    def is_open(self, host: str) -> bool:
        with self._lock:
            if host in self._lane_a_only:
                return True
            until = self._open_until.get(host, 0)
            if until > time.monotonic():
                return True
            return False

    def is_lane_a_only(self, host: str) -> bool:
        with self._lock:
            return host in self._lane_a_only

    def trip_count(self, host: str) -> int:
        with self._lock:
            return self._trips.get(host, 0)


# ── progress tracking / live display ───────────────────────────────────────
class ProgressTracker:

    def __init__(self, console: Console | None = None, sources: Any = ()) -> None:
        self.console = console
        self.target = 0
        self.source_names: list[str] = []
        for src in sources or ():
            name = src.name if isinstance(src, SourceConfig) else (src or {}).get("name", "")
            if name:
                self.source_names.append(name)
        self._records: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def init_source(self, name: str) -> None:
        with self._lock:
            self._records.setdefault(
                name, {"count": 0, "status": "init", "detail": "", "errors": 0, "last_update": time.time()}
            )
            if name not in self.source_names:
                self.source_names.append(name)

    def set_status(self, name: str, status: str, detail: str = "") -> None:
        with self._lock:
            rec = self._records.get(name)
            if rec is None:
                rec = {"count": 0, "status": "init", "detail": "", "errors": 0, "last_update": time.time()}
                self._records[name] = rec
            rec["status"] = status
            rec["detail"] = (detail or "")[:60]
            rec["last_update"] = time.time()

    def add_count(self, name: str, n: int = 1) -> None:
        with self._lock:
            rec = self._records.get(name)
            if rec is None:
                rec = {"count": 0, "status": "init", "detail": "", "errors": 0, "last_update": time.time()}
                self._records[name] = rec
            rec["count"] += n
            rec["last_update"] = time.time()

    def add_error(self, name: str) -> None:
        with self._lock:
            rec = self._records.get(name)
            if rec is None:
                rec = {"count": 0, "status": "init", "detail": "", "errors": 0, "last_update": time.time()}
                self._records[name] = rec
            rec["errors"] += 1
            rec["last_update"] = time.time()

    def get_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {name: rec.copy() for name, rec in self._records.items()}


def _render_progress(tracker: ProgressTracker, elapsed: float) -> None:
    data = tracker.get_all()
    total = sum(rec["count"] for rec in data.values())
    errors = sum(rec.get("errors", 0) for rec in data.values())
    if tracker.console is not None:
        for name in tracker.source_names or sorted(data.keys()):
            rec = data.get(name, {"count": 0, "status": "-", "detail": "", "errors": 0, "last_update": 0.0})
            stalled = " [dim](stalled)[/dim]" if rec["last_update"] and time.time() - rec["last_update"] > 45 else ""
            tracker.console.print(
                f"  [cyan]{name[:26]:<26}[/cyan] {rec['status']:<12} {rec['count']:>4}  {rec['detail']}{stalled}"
            )
        tracker.console.print(
            f"[magenta]news-crawl[/magenta] {total}/{tracker.target} articles, "
            f"errors {errors}, elapsed {elapsed:.0f}s"
        )
    else:
        for name in tracker.source_names or sorted(data.keys()):
            rec = data.get(name, {"count": 0, "status": "-", "detail": "", "errors": 0, "last_update": 0.0})
            _log.info("%-26s %-12s %d %s", name, rec["status"], rec["count"], rec["detail"])


def print_live_progress(tracker: ProgressTracker, stop_event: threading.Event | None = None, interval: float = 1.5) -> None:
    """Background loop that repaints crawl progress; run in a daemon thread."""
    started = time.time()
    while True:
        if stop_event is not None:
            if stop_event.wait(interval):
                break
        else:  # legacy: bare-tracker mode runs until the process exits
            time.sleep(interval)
        _render_progress(tracker, time.time() - started)


# ── configuration ───────────────────────────────────────────────────────────
@dataclass
class SourceConfig:
    """A single news site to crawl."""

    name: str = ""
    base_url: str = ""
    max_articles: int | None = None
    allowed_domains: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceConfig:
        base_url = (data.get("base_url") or data.get("url") or "").strip()
        if base_url and not base_url.startswith(("http://", "https://")):
            base_url = "https://" + base_url
        parsed = urlparse(base_url)
        name = data.get("name") or parsed.netloc.replace("www.", "") or base_url
        allowed = data.get("allowed_domains") or ([parsed.netloc] if parsed.netloc else [])
        per_source = data.get("max_articles")
        cap = int(per_source) if isinstance(per_source, int) else None
        return cls(name=name, base_url=base_url, max_articles=cap, allowed_domains=list(allowed))


@dataclass
class PlaywrightConfig:
    """Playwright fallback fetch settings."""

    headless: bool = True
    timeout_ms: int = 25_000
    captcha_timeout_sec: int = 300
    scroll_rounds: int = 2
    scroll_delay_ms: int = 900
    wait_until: str = "domcontentloaded"
    viewport: tuple[int, int] = (1920, 1080)
    stealth: bool = True
    persistent_context: bool = False
    context_storage_path: str | None = None


# ── link/export helpers ─────────────────────────────────────────────────────
_ARTICLE_PATTERNS = (
    re.compile(r"/\d{4}/\d{2}/"),
    re.compile(r"/(articles|videos)/[a-z0-9]{10,}"),
    re.compile(r"/\d{6,}"),
)


def _plausible_article(url: str) -> bool:
    path = urlparse(url).path
    # Skip obvious index/archive paths
    if any(pat in path for pat in ("/content-index", "/pages/content-index", "/archive/", "/index/", "/sitemap")):
        return False
    for pat in _ARTICLE_PATTERNS:
        if pat.search(path):
            return True
    # Real articles have descriptive slugs with multiple dashes
    return path.count("-") >= 3 and len(path) > 20


def news_link_extractor(soup: BeautifulSoup, base_url: str, max_links: int = 400) -> list[str]:
    """Extract candidate *article* URLs from a homepage/section page."""
    links: list[str] = []
    seen: set[str] = set()
    selectors = [
        "a[href*='/news/articles/']",      # BBC
        "a[href*='/articles/']",
        "a[href*='/2024/']", "a[href*='/2025/']", "a[href*='/2026/']",
        "article a[href]",
        ".story a[href]", ".post a[href]", ".news-item a[href]", ".headline a[href]",
        "[data-testid*='headline'] a[href]",
        "h2 a[href]", "h3 a[href]",
        "a[href*='/news/'][href*='-']",
        "a[href*='/story/']", "a[href*='/post/']",
    ]
    for selector in selectors:
        for anchor in soup.select(selector):
            href = anchor.get("href") or ""
            if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
                continue
            href = urljoin(base_url, href)
            parsed = urlparse(href)
            if parsed.scheme not in ("http", "https"):
                continue
            if not _same_site(href, base_url):
                continue
            if any(pat in href for pat in _SKIP_LINK_PATTERNS):
                continue
            if not _plausible_article(href):
                continue
            key = _normalize_url_key(href)
            if key in seen:
                continue
            seen.add(key)
            links.append(href)
            if len(links) >= max_links:
                return links
    return links


_GOOGLE_HREF_RE = re.compile(r'href="(https?://(?![^"]*\.?google\.)/[^"]+)"')
_URL_LIKE_RE = re.compile(r"https?://[\x21-\x7e]+?https?://|https?://[\x21-\x7e]+")


def _decode_google_news_token(gn_url: str) -> str | None:
    """Best-effort: some Google News tokens still embed the article URL in
    base64-encoded protobuf fields (classic ``CBMi...`` tokens).

    Returns the article URL, or ``None`` when the token is opaque
    (modern ``AU_yqL`` scheme) or garbage.
    """
    path = urlparse(gn_url).path
    token = path.rsplit("/rss/articles/", 1)[-1].rstrip("/") or ""
    if not token:
        return None
    token = token.split("?", 1)[0]
    pad = "=" * (-len(token) % 4)
    try:
        raw = base64.urlsafe_b64decode(token + pad)
    except Exception:
        return None
    text = raw.decode("latin-1", errors="ignore")
    candidates = [c for c in _URL_LIKE_RE.findall(text) if "google.com" not in c]
    if not candidates:
        return None
    # protobuf may append a second (junk) URL; take the cleanest one
    best = min(candidates, key=len)
    return best.strip(" \\\"\x00\x7f") or None


def _resolve_google_news_url(html: str, current_url: str) -> str | None:
    """Google News item pages embed/link the real article URL."""
    try:
        soup = parse(html)
        for anchor in soup.find_all("a", href=True):
            href = urljoin(current_url, anchor["href"])
            parsed = urlparse(href)
            if parsed.scheme in ("http", "https") and "google.com" not in parsed.netloc:
                return href
        match = _GOOGLE_HREF_RE.search(html)
        if match:
            return match.group(1)
    except Exception:
        pass
    return None


# ── article extraction ─────────────────────────────────────────────────────
def extract_article_data(soup: BeautifulSoup, url: str, use_ldjson: bool = True) -> list[dict]:
    """Extract article data: ld+json preferred, NEWS_SCHEMA (CSS) fallback.

    Returns ``[{title, description, author, time_published, article_id,
    source_url}]``.
    """
    records: list[dict] = []
    seen_titles: set[str] = set()

    if use_ldjson:
        try:
            ld_items = extract_ld_json(soup)
        except Exception:
            ld_items = []
        for art in ld_items:
            title = (art.get("headline") or "").strip()
            if not title or title.lower() in seen_titles:
                continue
            author = art.get("author")
            if isinstance(author, dict):
                author = author.get("name", "")
            elif isinstance(author, list) and author:
                first = author[0]
                author = first.get("name", "") if isinstance(first, dict) else str(first)
            try:
                page_ref = art.get("mainEntityOfPage")
                url_out = art.get("url") or (page_ref.get("@id", "") if isinstance(page_ref, dict) else "")
            except Exception:
                url_out = ""
            seen_titles.add(title.lower())
            records.append({
                "title": title,
                "description": (art.get("description") or "").strip(),
                "author": (author or "").strip(),
                "time_published": art.get("datePublished", ""),
                "article_id": art.get("@id") or art.get("identifier") or "",
                "source_url": url_out or url,
            })
        if records:
            return records

    try:
        batch = NEWS_SCHEMA.extract(soup, base_url=url)
    except Exception:
        return records
    for rec in batch:
        title = (rec.get("title") or "").strip()
        if not title or title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())
        records.append({
            "title": title,
            "description": (rec.get("description") or "").strip(),
            "author": (rec.get("author") or "").strip(),
            "time_published": rec.get("published_at", ""),
            "article_id": rec.get("article_id") or rec.get("id") or "",
            "source_url": rec.get("source_urls") or rec.get("url") or url,
        })
    return records


# ── Playwright fallback (thread-local browsers, slot-bounded) ───────────────
class _PlaywrightRuntime:
    """A sync Playwright instance + its browser, owned by one worker thread."""

    def __init__(self, config: PlaywrightConfig) -> None:
        self.config = config
        self.pw: Any = None
        self.browser: Any = None

    def ensure(self) -> bool:
        if self.pw is not None:
            return self.browser is not None
        if not PLAYWRIGHT_AVAILABLE:
            return False
        try:
            self.pw = sync_playwright().start()
            self.browser = self.pw.chromium.launch(
                headless=self.config.headless,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                    "--disable-web-security",
                    "--disable-features=IsolateOrigins,site-per-process",
                ],
            )
        except Exception as exc:
            _log.warning("playwright launch failed: %s", exc)
            self.teardown()
            return False
        return self.browser is not None

    def teardown(self) -> None:
        try:
            if self.browser is not None:
                self.browser.close()
        except Exception:
            pass
        try:
            if self.pw is not None:
                self.pw.stop()
        except Exception:
            pass
        self.browser = None
        self.pw = None


_pw_tlocal = threading.local()
_pw_registry: list[_PlaywrightRuntime] = []
_pw_registry_lock = threading.Lock()
_pw_slots = threading.BoundedSemaphore(4)  # cap concurrent Chromium browsers


def _thread_playwright(config: PlaywrightConfig) -> _PlaywrightRuntime | None:
    runtime = getattr(_pw_tlocal, "runtime", None)
    if runtime is not None and runtime.browser is not None:
        return runtime
    if getattr(_pw_tlocal, "broken", False):
        return None
    runtime = _PlaywrightRuntime(config)
    if not runtime.ensure():
        _pw_tlocal.broken = True
        return None
    _pw_tlocal.runtime = runtime
    with _pw_registry_lock:
        _pw_registry.append(runtime)
    return runtime


def _drop_thread_playwright() -> None:
    _pw_tlocal.runtime = None
    _pw_tlocal.broken = True


def _playwright_cleanup_atexit() -> None:
    for runtime in _pw_registry:
        runtime.teardown()


atexit.register(_playwright_cleanup_atexit)


def _detect_captcha(page: Any) -> bool:
    captcha_selectors = [
        'iframe[src*="recaptcha"]', "div.g-recaptcha", "#recaptcha",
        'iframe[src*="hcaptcha"]', "div.h-captcha",
        "#challenge-form", ".cf-challenge-form",
        'img[alt*="captcha" i]', 'input[name*="captcha"]',
        'div[id*="captcha"]', 'div[class*="captcha"]',
        'text=/verify you are human/i',
    ]
    for selector in captcha_selectors:
        try:
            if page.locator(selector).count() > 0:
                return True
        except Exception:
            pass
    return False


def _wait_for_captcha(page: Any, source_name: str, url: str, console: Console | None, timeout_sec: int, headless: bool = True) -> None:
    from rich.console import Console

    console = console or Console()

    if headless:
        # In headless: no human present — skip CAPTCHA immediately
        if _detect_captcha(page):
            console.print(f"[yellow]CAPTCHA detected on {source_name} (headless — skipping URL)[/yellow]")
        return

    # Headed mode: brief wait for human solve, then skip
    console.print(f"\n[bold yellow]CAPTCHA detected on {source_name}[/bold yellow]")
    console.print(f"[dim]URL: {url}[/dim]")
    console.print("[bold cyan]Solve the CAPTCHA in the browser window (30s max)...[/bold cyan]")
    start = time.time()
    while time.time() - start < min(timeout_sec, 30):
        if not _detect_captcha(page):
            console.print("[green]CAPTCHA solved.[/green]")
            page.wait_for_timeout(1500)
            return
        time.sleep(2)
    console.print(f"[yellow]CAPTCHA timeout after 30s — skipping URL[/yellow]")


def fetch_with_playwright(
    url: str,
    config: PlaywrightConfig | None = None,
    source_name: str = "",
    console: Console | None = None,
) -> str | None:
    """Fetch *url* with a shared per-thread Chromium instance; returns HTML or None.

    CAPTCHA wait engages in both headed and headless modes.
    """
    if not PLAYWRIGHT_AVAILABLE:
        return None
    config = config or PlaywrightConfig()
    with _pw_slots:
        runtime = _thread_playwright(config)
        if runtime is None or runtime.browser is None:
            return None
        acquired = getattr(_pw_tlocal, "page_lock", None)
        if acquired is None:
            acquired = threading.Lock()
            _pw_tlocal.page_lock = acquired
        with acquired:
            context = None
            try:
                # Persistent context for cookie/session reuse
                if config.persistent_context:
                    context = getattr(_pw_tlocal, "persistent_context", None)
                    if context is None:
                        context = runtime.browser.new_context(
                            user_agent=_USER_AGENT,
                            viewport={"width": config.viewport[0], "height": config.viewport[1]},
                        )
                        # Load storage state if path provided
                        if config.context_storage_path:
                            storage_path = Path(config.context_storage_path)
                            if storage_path.exists():
                                try:
                                    import json
                                    storage = json.loads(storage_path.read_text(encoding="utf-8"))
                                    if "cookies" in storage:
                                        context.add_cookies(storage["cookies"])
                                    if "origins" in storage:
                                        for origin in storage["origins"]:
                                            context.add_cookies(origin.get("localStorage", []))
                                except Exception as exc:
                                    _log.debug("failed to load storage state: %s", exc)
                        _pw_tlocal.persistent_context = context
                else:
                    context = runtime.browser.new_context(
                        user_agent=_USER_AGENT,
                        viewport={"width": config.viewport[0], "height": config.viewport[1]},
                    )

                page = context.new_page()

                # Apply stealth script to page
                if config.stealth:
                    try:
                        from playwright_stealth import stealth_sync
                        stealth_sync(page)
                    except ImportError:
                        _log.debug("playwright-stealth not installed; skipping stealth")
                    except Exception as exc:
                        _log.debug("stealth_sync failed: %s", exc)

                page.goto(url, timeout=config.timeout_ms, wait_until=config.wait_until)
                if _detect_captcha(page):
                    _wait_for_captcha(page, source_name, url, console, config.captcha_timeout_sec, config.headless)
                    if _detect_captcha(page):
                        page.close()
                        return None
                for _ in range(config.scroll_rounds):
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(config.scroll_delay_ms)
                    if _detect_captcha(page):
                        _wait_for_captcha(page, source_name, url, console, config.captcha_timeout_sec, config.headless)
                        if _detect_captcha(page):
                            page.close()
                            return None
                html = page.content()

                # Close the page to avoid accumulating tabs
                page.close()

                # Save storage state if persistent context
                if config.persistent_context and config.context_storage_path:
                    try:
                        import json
                        storage = context.storage_state()
                        storage_path = Path(config.context_storage_path)
                        storage_path.parent.mkdir(parents=True, exist_ok=True)
                        storage_path.write_text(json.dumps(storage), encoding="utf-8")
                    except Exception as exc:
                        _log.debug("failed to save storage state: %s", exc)

                if not config.persistent_context:
                    context.close()
                return html
            except Exception as exc:
                _log.debug("playwright fetch failed for %s: %s", url, exc)
                # the renderer may be wedged: rebuild the browser next call
                try:
                    if 'page' in locals() and page is not None:
                        page.close()
                except Exception:
                    pass
                try:
                    if context is not None and not config.persistent_context:
                        context.close()
                except Exception:
                    pass
                runtime.browser = None
                try:
                    if runtime.pw is not None:
                        runtime.pw.stop()
                except Exception:
                    pass
                runtime.pw = None
                if not runtime.ensure():  # type: ignore[unreachable]
                    _drop_thread_playwright()
                return None


# ── coordinator ────────────────────────────────────────────────────────────
class NewsCrawlEngine:
    """Threaded multi-source news crawler with checkpoint support."""

    def __init__(
        self,
        sources: list[dict | SourceConfig],
        max_articles: int = 100_000,
        max_articles_per_source: int = 1_000,
        max_workers: int = 8,
        article_concurrency: int = 16,
        crawl_depth: int = 2,
        crawl_delay: float = 1.0,
        checkpoint_path: str | None = ".news_checkpoint.json",
        checkpoint_interval: int = 25,
        proxy_pool: list[str] | None = None,
        proxy_strategy: str = "round_robin",
        impersonate: str | bool | None = None,
        timeout: int = 30,
        retries: int = 3,
        export_format: str | None = "csv",
        output_path: str | None = "1_scraping/exports/news_articles.csv",
        console: Console | None = None,
        resume: bool = False,
        playwright_headless: bool = True,
        playwright_fallback: bool = True,
        playwright_stealth: bool = True,
        playwright_persistent: bool = False,
        playwright_context_storage: str | None = None,
        captcha_timeout_sec: int = 300,
        max_seeds_per_source: int = _SEED_CAP_PER_SOURCE,
        max_age_days: int = 30,
        db_path: str | Path | None = None,
        db_dsn: str | None = None,
    ) -> None:
        sources_cfg = [
            src if isinstance(src, SourceConfig) else SourceConfig.from_dict(src)
            for src in (sources or [])
        ]
        self.sources = [src for src in sources_cfg if src.base_url]
        self.max_articles = max(0, int(max_articles))
        self.max_articles_per_source = max(0, int(max_articles_per_source))
        self.max_workers = max(1, int(max_workers))
        self.article_concurrency = max(1, int(article_concurrency))
        self.crawl_depth = max(0, int(crawl_depth))
        self.crawl_delay = max(0.0, float(crawl_delay))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.checkpoint_interval = max(1, int(checkpoint_interval))
        self.proxy_pool = list(proxy_pool or [])
        self.proxy_strategy = proxy_strategy
        self.impersonate = impersonate
        self.timeout = int(timeout)
        self.connect_timeout = 5
        self.total_timeout = 15
        self.retries = max(0, int(retries))
        self.export_format = (export_format or "csv").lower()
        # Resolved here rather than in the signature so a `--data-home`, SUPESCRAP_HOME or config-file
        # home chosen after this module was imported still lands on the right file.
        self.output_path = Path(config.default(output_path)) if output_path else None
        self.console = console
        self.resume = bool(resume)
        self.playwright_fallback = bool(playwright_fallback)
        self.playwright_cfg = PlaywrightConfig(
            headless=playwright_headless,
            stealth=playwright_stealth,
            persistent_context=playwright_persistent,
            context_storage_path=playwright_context_storage,
            captcha_timeout_sec=captcha_timeout_sec,
        )
        self.max_seeds_per_source = max(1, int(max_seeds_per_source))
        self.max_age_days = max(0, int(max_age_days))
        db_target = db_path or db_dsn

        # shared crawl state
        self.progress_tracker: ProgressTracker | None = None
        self._stop_event = threading.Event()
        self._progress_stop = threading.Event()
        self._stats_stop = threading.Event()
        self._watchdog_stop = threading.Event()
        self._progress_thread: threading.Thread | None = None
        self._throttle = _HostThrottle(self.crawl_delay)
        self._source_count_cache: dict[str, int] = {}
        self._new_articles: list[dict] = []
        self._local = threading.local()
        self._gn_meta: dict[str, dict] = {}                 # google-news URL -> item metadata
        self._bfs_visited: dict[str, set[str]] = {}         # source name -> visited crawl URLs
        self._pw_fail: dict[str, int] = {}                  # consecutive PW failures per host
        self._pw_disabled: set[str] = set()                 # hosts with PW circuit-broken open
        self._pw_max_fail = 4

        # Circuit breaker (Phase 1-D)
        self.circuit_breaker = _CircuitBreaker()

        # Per-domain stats (Phase 0: measurable per-domain progress)
        self._domain_stats: dict[str, dict[str, Any]] = {}
        self._stats_lock = threading.Lock()
        self._stats_start = time.monotonic()

        # Persistent frontier (SQLite WAL) — always active. Replaces
        # .news_checkpoint.json, in-memory _Dedup, _path_keys, articles_buffer, all_articles.
        # Only use a file-based frontier when db_path/db_dsn is explicitly given;
        # otherwise use in-memory for test isolation. checkpoint_path is for the
        # JSON resume file only, not the frontier DB.
        if db_target:
            frontier_path = db_target
        else:
            frontier_path = ":memory:"
        self.frontier = Frontier(db_path=frontier_path)

    # ── public ──────────────────────────────────────────────────────────
    def stop(self) -> None:
        """Signal all workers to finish as soon as possible."""
        self._stop_event.set()

    @property
    def all_articles(self) -> list[dict]:
        """Articles added during this engine's lifetime (backward-compat)."""
        return self._new_articles

    def run(self) -> list[dict]:
        """Run the multi-source crawler and return all collected articles."""
        if not self.sources:
            if self.console:
                self.console.print("[red]No sources provided[/red]")
            return []

        # Setup progress tracker and its live display thread
        self.progress_tracker = ProgressTracker(self.console, self.sources)
        self.progress_tracker.target = self.max_articles
        self._start_progress_thread()
        self._start_stats_thread()
        self._start_watchdog_thread()

        if self.console:
            self.console.print(
                f"[bold cyan]Starting news crawl: {len(self.sources)} sources, "
                f"target {self.max_articles} articles[/bold cyan]"
            )
            if self.checkpoint_path:
                self.console.print(
                    f"[dim]Frontier DB: {self.frontier.db_path}[/dim]"
                )
            if self.resume:
                self.console.print("[yellow]Resuming from checkpoint...[/yellow]")

        self._load_checkpoint()

        # Phase 1-B: asyncio scheduler with curl_cffi AsyncSession
        try:
            results = asyncio.run(self._run_async())
        except KeyboardInterrupt:
            if self.console:
                self.console.print("\n[yellow]Interrupted — flushing progress...[/yellow]")
        finally:
            self._stop_event.set()
            self._stats_stop.set()
            self._watchdog_stop.set()
            self.frontier.flush()
            self._progress_stop.set()

        total = self.frontier.article_count()
        if self.console:
            self.console.print(f"\n[bold green]Crawl complete: {total} articles[/bold green]")

        # Final outputs for backward compatibility (CSV + JSON checkpoint).
        if self.output_path:
            try:
                self.output_path.parent.mkdir(parents=True, exist_ok=True)
                if self.resume and self.output_path.exists():
                    # Append new articles (in-memory DB doesn't have old ones)
                    with self.output_path.open("a", newline="", encoding="utf-8") as f:
                        writer = _csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
                        for rec in self._new_articles:
                            writer.writerow({k: rec.get(k, "") for k in CSV_FIELDS})
                else:
                    # Fresh run: stream from DB
                    self.frontier.export_csv(self.output_path, fields=CSV_FIELDS)
                if self.console:
                    self.console.print(f"[green]Exported CSV:[/green] {self.output_path}")
            except Exception as exc:
                if self.console:
                    self.console.print(f"[red]CSV export failed:[/red] {exc}")
        if self.checkpoint_path:
            try:
                stats = self.frontier.stats()
                src_counts = self.frontier.source_counts()
                seen = [r["url_canon"] for r in self.frontier.read_all_articles()]
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                self.checkpoint_path.write_text(
                    json.dumps({
                        "version": 1,
                        "saved_at": _now_utc(),
                        "total": total,
                        "source_counts": src_counts,
                        "seen": seen[:10000],
                        "stats": stats,
                    }, ensure_ascii=False),
                    encoding="utf-8",
                )
            except Exception as exc:
                _log.warning("checkpoint write failed: %s", exc)
                if self.console:
                    self.console.print(f"[red]Checkpoint write failed:[/red] {exc}")

        articles = list(self._new_articles)
        self.frontier.close()
        return articles

    async def _run_async(self) -> None:
        """Async crawl loop: discovery and fetching run concurrently."""
        # Global concurrency: 96 in-flight
        global_sem = asyncio.Semaphore(96)
        # Per-host semaphores and token buckets
        host_sems: dict[str, asyncio.Semaphore] = {}
        token_buckets: dict[str, _TokenBucket] = {}
        session_mgr = _AsyncSessionManager(
            impersonate="chrome124" if self.impersonate is True else (self.impersonate or "chrome124")
        )

        # Discovery concurrency: 16 sources at once
        discovery_sem = asyncio.Semaphore(16)

        async def discover_source(source: SourceConfig) -> None:
            """Run discovery for a source in a thread, pushing seeds into frontier."""
            async with discovery_sem:
                tracker = self.progress_tracker or ProgressTracker(None, [source])
                tracker.init_source(source.name)
                try:
                    await asyncio.to_thread(self._discover_and_enqueue, source, tracker)
                except Exception as exc:
                    _log.debug("discovery failed for %s: %s", source.name, exc)
                    tracker.add_error(source.name)

        # One async task per source (fetching)
        async def crawl_source(source: SourceConfig) -> None:
            tracker = self.progress_tracker or ProgressTracker(None, [source])
            tracker.init_source(source.name)

            domain = _host_of(source.base_url)
            if domain not in host_sems:
                host_sems[domain] = asyncio.Semaphore(3)
            if domain not in token_buckets:
                token_buckets[domain] = _TokenBucket()
            host_sem = host_sems[domain]
            token_bucket = token_buckets[domain]

            cap = self._cap_for(source)

            while not self._stop_event.is_set():
                if self._target_reached() or self._source_count(source.name) >= cap:
                    break

                batch = self.frontier.claim_batch(
                    limit=max(1, min(32, cap - self._source_count(source.name))),
                    source=source.name,
                )
                if not batch:
                    # Idle briefly if frontier is empty (discovery may still be running)
                    await asyncio.sleep(1.0)
                    continue

                tracker.set_status(source.name, "fetching", f"claiming {len(batch)} URLs")

                async def fetch_one(item: dict) -> None:
                    url_canon = item["url_canon"]
                    art_url = item.get("original_url") or item.get("url_canon") or ""
                    if not art_url.startswith("http"):
                        art_url = "https://" + art_url

                    # Google News redirect handling
                    if _is_google_news_url(art_url):
                        meta = self._gn_meta.get(art_url, {})
                        real_url = _decode_google_news_token(art_url) or self._resolve_gn(art_url)
                        if real_url and not _is_google_news_url(real_url):
                            if _site_core(real_url) not in self._family_cores(source):
                                self.frontier.mark_done(url_canon, None)
                                return
                            method, records, _latency = await self._fetch_article_async(
                                real_url, source.name, session_mgr, token_bucket, global_sem, host_sem
                            )
                            if records:
                                for data in records:
                                    self._record_article(source, data, method)
                                self.frontier.mark_done(url_canon, 200)
                            else:
                                self.frontier.mark_failed(url_canon)
                            return
                        rec = self._feed_meta_record(art_url, meta)
                        if rec:
                            self._record_article(source, rec, "gn-index")
                            self.frontier.mark_done(url_canon, 200)
                        else:
                            self.frontier.mark_failed(url_canon)
                        return

                    method, records, _latency = await self._fetch_article_async(
                        art_url, source.name, session_mgr, token_bucket, global_sem, host_sem
                    )
                    if not method:
                        self.frontier.mark_failed(url_canon)
                        return
                    for data in records:
                        self._record_article(source, data, method)
                        if self._target_reached():
                            break
                    self.frontier.mark_done(url_canon, 200)

                await asyncio.gather(*(fetch_one(item) for item in batch))

                if self._target_reached():
                    break

            tracker.set_status(source.name, "done", f"{self._source_count(source.name)} articles")

        # Run discovery and fetching concurrently
        discovery_tasks = [asyncio.create_task(discover_source(src)) for src in self.sources]
        fetch_tasks = [asyncio.create_task(crawl_source(src)) for src in self.sources]

        try:
            await asyncio.gather(*discovery_tasks, *fetch_tasks)
        finally:
            await session_mgr.close_all()


    def _start_progress_thread(self) -> None:
        if self._progress_thread is None:
            self._progress_thread = threading.Thread(
                target=print_live_progress,
                args=(self.progress_tracker, self._progress_stop),
                kwargs={"interval": max(4.0, float(self.checkpoint_interval) / 20)},
                daemon=True,
                name="news-progress",
            )
            self._progress_thread.start()

    def _start_stats_thread(self) -> None:
        self._stats_thread = threading.Thread(
            target=self._stats_logger,
            args=(self._stats_stop,),
            kwargs={"interval": 30.0},
            daemon=True,
            name="news-stats",
        )
        self._stats_thread.start()

    def _start_watchdog_thread(self) -> None:
        self._watchdog_thread = threading.Thread(
            target=self._watchdog,
            args=(self._watchdog_stop,),
            daemon=True,
            name="news-watchdog",
        )
        self._watchdog_thread.start()

    def _watchdog(self, stop_event: threading.Event) -> None:
        """Flag any 60s window with zero new records and dump per-domain states."""
        last_count = 0
        last_check = time.monotonic()
        while not stop_event.wait(10.0):
            current_count = self.frontier.article_count()
            now = time.monotonic()
            if current_count == last_count and (now - last_check) >= 60:
                _log.warning("WATCHDOG: no new records in last 60s")
                self._log_domain_stats(now - self._stats_start)
                last_check = now
            if current_count > last_count:
                last_count = current_count
                last_check = now

    # ── checkpoint / resume ────────────────────────────────────────────
    def _load_checkpoint(self) -> None:
        """Restore seen URLs and source counts from a JSON checkpoint into the frontier."""
        if not self.resume or self.checkpoint_path is None:
            return
        try:
            data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        except Exception as exc:
            if self.console:
                self.console.print(f"[yellow]Could not read checkpoint: {exc}[/yellow]")
            return
        seen = data.get("seen") or []
        from .news_crawler import _normalize_url_key as _nk
        now = time.time()
        with self.frontier._lock:
            for url in seen:
                canon = _nk(url)
                try:
                    self.frontier._conn.execute(
                        "INSERT INTO urls (url_canon, source, via, pub_date, state, attempts, next_try_at, updated_at) "
                        "VALUES (?, 'resumed', 'checkpoint', NULL, 'done', 0, ?, ?) "
                        "ON CONFLICT(url_canon) DO NOTHING",
                        (canon, now, now),
                    )
                except Exception:
                    pass
            self.frontier._conn.commit()
        counts = data.get("source_counts") or {}
        self._source_count_cache: dict[str, int] = {
            str(k): int(v) for k, v in counts.items() if isinstance(v, int)
        }
        if self.console:
            self.console.print(
                f"[dim]Restored {len(seen)} seen URLs, {sum(self._source_count_cache.values())} counts from checkpoint[/dim]"
            )

    def _source_count(self, source_name: str) -> int:
        """Per-source article count, blending cache + frontier."""
        cached = self._source_count_cache.get(source_name, 0)
        frontier_count = self.frontier.article_count(source_name)
        return max(cached, frontier_count)

    # ── bookkeeping ────────────────────────────────────────────────────
    def _target_reached(self) -> bool:
        return self.frontier.article_count() >= self.max_articles

    def _cap_for(self, source: SourceConfig) -> int:
        if source.max_articles is not None:
            return source.max_articles
        # Dynamic quota: 5% of target, redistribute when source runs dry
        soft_cap = max(1, int(self.max_articles * 0.05))
        return min(soft_cap, self.max_articles_per_source)

    def _family_cores(self, source: SourceConfig) -> set[str]:
        """Registrable-domain cores identifying a source's own host family."""
        cores = {_site_core(d) for d in source.allowed_domains or []}
        cores.add(_site_core(source.base_url))
        cores.discard("")
        return cores

    def _family_urls(self, records: list[dict], fetched_url: str, family: set[str]) -> list[dict]:
        """Force record URLs onto the fetched page's host.

        Syndicated articles keep the original outlet's canonical URL in their
        ld+json (``url`` / ``mainEntityOfPage``); recording it would attribute
        e.g. a Hollywood Reporter piece hosted on bbc.com to hollywoodreporter.
        """
        for data in records:
            url_out = (data.get("source_url") or "").strip()
            if not url_out or (_site_core(url_out) not in family and not _is_google_news_url(url_out)):
                data["source_url"] = fetched_url
        return records

    def _record_article(self, source: SourceConfig, article_data: dict, method: str) -> bool:
        """Add a deduped article record; returns False if discarded."""
        title = (article_data.get("title") or "").strip()
        if not title:
            return False
        article_url = article_data.get("source_url") or article_data.get("article_url") or ""
        if not article_url:
            return False

        # Recency filter: reject articles older than max_age_days
        pub_date = article_data.get("time_published") or ""
        if pub_date and self.max_age_days > 0:
            from datetime import datetime, timezone, timedelta
            try:
                # Try ISO 8601 first
                dt = datetime.fromisoformat(pub_date.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                cutoff = datetime.now(timezone.utc) - timedelta(days=self.max_age_days)
                if dt < cutoff:
                    return False
            except (ValueError, TypeError):
                pass  # Can't parse date, allow through

        url_canon = _normalize_url_key(article_url)

        # Durable dedup via the frontier: url_canon is the PK, ON CONFLICT DO NOTHING.
        path_key = f"{source.name}|{urlparse(article_url).path}" if article_url else ""
        if path_key and not self.frontier.add_path_key(path_key, source.name):
            return False
        title_hash = hashlib.sha1((title.lower() + (article_data.get("time_published") or "")[:10]).encode()).hexdigest()
        record = {
            "source_name": source.name,
            "website_url": source.base_url,
            "article_url": article_url,
            "article_id": article_data.get("article_id", ""),
            "title": title,
            "description": article_data.get("description", ""),
            "author": article_data.get("author", ""),
            "time_published": article_data.get("time_published", ""),
            "scraped_at": _now_utc(),
            "source_urls": article_url,
            "method": method,
            "url_canon": url_canon,
            "title_hash": title_hash,
        }
        inserted = self.frontier.record_article(record)
        if not inserted:
            return False

        # Update per-source count cache for cap/resume checks.
        self._source_count_cache[source.name] = (
            self._source_count_cache.get(source.name, 0) + 1
        )
        # Track new articles for this engine lifetime.
        self._new_articles.append(record)

        if self.progress_tracker is not None:
            self.progress_tracker.add_count(source.name)
        if self._target_reached():
            self._stop_event.set()
        return True

    # ── per-domain stats (Phase 0) ─────────────────────────────────────────
    def _domain_stat(self, domain: str, field: str, delta: Any = 1) -> None:
        with self._stats_lock:
            rec = self._domain_stats.setdefault(
                domain,
                {
                    "discovered": 0,
                    "fetched": 0,
                    "ok": 0,
                    "blocked": 0,
                    "duplicate": 0,
                    "stale": 0,
                    "failed": 0,
                    "latencies": [],
                    "last_log": 0.0,
                },
            )
            if field == "latency":
                rec["latencies"].append(float(delta))
                if len(rec["latencies"]) > 200:
                    rec["latencies"] = rec["latencies"][-200:]
            else:
                rec[field] = rec.get(field, 0) + delta

    def _domain_latency_pct(self, domain: str, pct: float) -> float:
        with self._stats_lock:
            rec = self._domain_stats.get(domain)
            if not rec or not rec["latencies"]:
                return 0.0
            lat = sorted(rec["latencies"])
            idx = int(pct / 100.0 * (len(lat) - 1))
            return lat[max(0, min(idx, len(lat) - 1))]

    def _log_domain_stats(self, elapsed: float) -> None:
        with self._stats_lock:
            stats = dict(self._domain_stats)
        if not stats:
            return
        lines = []
        for domain in sorted(stats):
            rec = stats[domain]
            p50 = self._domain_latency_pct(domain, 50)
            p95 = self._domain_latency_pct(domain, 95)
            lines.append(
                f"[stats] {domain}: discovered={rec['discovered']} fetched={rec['fetched']} "
                f"ok={rec['ok']} blocked={rec['blocked']} dup={rec['duplicate']} "
                f"stale={rec['stale']} failed={rec['failed']} "
                f"p50={p50:.2f}s p95={p95:.2f}s"
            )
        if self.console:
            self.console.print("[dim]" + "  |  ".join(lines) + "[/dim]")
        else:
            _log.info("DOMAIN_STATS %s", "  |  ".join(lines))

    def _stats_logger(self, stop_event: threading.Event, interval: float = 30.0) -> None:
        started = time.monotonic()
        while not stop_event.wait(interval):
            self._log_domain_stats(time.monotonic() - started)

    # ── fetching ───────────────────────────────────────────────────────
    def _static_fetch(self, url: str) -> str:
        self._throttle.wait(url)
        if self.impersonate:
            fetcher = getattr(self._local, "imp_fetcher", None)
            if fetcher is None:
                from .impersonate import DEFAULT_IMPERSONATE, ImpersonatingFetcher

                target = DEFAULT_IMPERSONATE if self.impersonate is True else str(self.impersonate)
                fetcher = ImpersonatingFetcher(
                    impersonate=target,
                    proxies=self.proxy_pool or None,
                    proxy_strategy=self.proxy_strategy,
                    timeout=(self.connect_timeout, self.total_timeout),
                    retries=self.retries,
                )
                self._local.imp_fetcher = fetcher
            try:
                return fetcher.fetch(url)
            except Exception as exc:
                _log.debug("impersonation fetch failed for %s: %s, falling back to requests", url, exc)
                return fetch_static(
                    url,
                    timeout=(self.connect_timeout, self.total_timeout),
                    retries=1,
                    proxies=None,
                )
        return fetch_static(
            url,
            timeout=(self.connect_timeout, self.total_timeout),
            retries=self.retries,
            proxies=None,
        )

    # ── seed discovery ─────────────────────────────────────────────────
    def _discover_rss_feeds(self, base_url: str) -> list[str]:
        if _looks_like_feed(base_url):
            return [base_url]
        feeds: list[str] = []
        # curated cross-domain feeds first (discovery misses these)
        host = _host_of(base_url).replace("www.", "").lower()
        feeds.extend(KNOWN_FEEDS.get(host, ()))
        try:
            soup = parse(self._static_fetch(base_url))
            for link in soup.find_all("link", rel="alternate"):
                type_attr = (link.get("type") or "").lower()
                href = link.get("href") or ""
                if href and ("rss" in type_attr or "atom" in type_attr or "xml" in type_attr):
                    if not href.startswith(("http://", "https://")):
                        href = urljoin(base_url, href)
                    feeds.append(href)
        except Exception as exc:
            _log.info("rss discovery failed for %s: %s", base_url, exc)
        if len(feeds) < 3:
            for path in ("/rss", "/feed", "/rss.xml", "/feed.xml", "/atom.xml", "/rss/"):
                if len(feeds) >= 6:
                    break
                probe = urljoin(base_url, path)
                if any(probe.rstrip("/") == f.rstrip("/") for f in feeds):
                    continue
                try:
                    self._throttle.wait(probe)
                    probe_html = fetch_static(probe, timeout=min(self.timeout, 6), retries=1)
                    if is_xml(probe_html):
                        feeds.append(probe)
                except Exception:
                    continue
        return _unique_links(feeds)

    def _google_news_urls(self, base_url: str) -> list[str]:
        """Slice Google News RSS by day (best-effort, max 100 items per query)."""
        import datetime as _dt
        domain = _host_of(base_url).replace("www.", "")
        if not domain:
            return []
        out: list[str] = []
        today = _dt.date.today()
        for i in range(min(self.max_age_days, 30)):
            d = today - _dt.timedelta(days=i)
            nxt = d + _dt.timedelta(days=1)
            query = urlencode({
                "q": f"site:{domain} after:{d.isoformat()} before:{nxt.isoformat()}",
                "hl": "en-US", "gl": "US", "ceid": "US:en",
            })
            out.append(f"https://news.google.com/rss/search?{query}")
        return out

    def _urls_from_feed(self, feed_url: str) -> tuple[list[str], dict[str, dict]]:
        """Fetch a feed; returns (article URLs, google-news metadata per URL).

        Google News items keep their real article URL hidden behind an opaque
        redirect token. Their RSS entries still carry title/description/pubDate,
        which we preserve in *meta* for a direct record when resolution fails.
        """
        try:
            html = self._static_fetch(feed_url)
        except Exception:
            return [], {}
        if not html or not is_xml(html):
            return [], {}
        try:
            batch = get_schema("rss").extract(parse(html), base_url=feed_url)
        except Exception:
            return [], {}
        urls: list[str] = []
        meta: dict[str, dict] = {}
        gn_feed = _is_google_news_url(feed_url)
        for rec in batch:
            url = rec.get("source_urls") or rec.get("url") or rec.get("link") or ""
            if not url.startswith("http"):
                continue
            if any(pat in url for pat in _SKIP_LINK_PATTERNS):
                continue
            urls.append(url)
            # Zero-fetch lane: capture feed metadata for ALL feeds (not just GN)
            description = re.sub(r"<[^>]+>", " ", rec.get("description") or "").strip()
            if description.lower().startswith(("read more", "view full text", "read the full")):
                description = ""
            meta[url] = {
                "title": rec.get("title") or "",
                "description": description,
                "published": rec.get("published_at") or rec.get("article_id", ""),
            }
        return urls, meta

    def _feed_meta_record(self, gn_url: str, meta: dict) -> dict | None:
        """Direct record straight off Google News feed metadata (no extraction)."""
        title = (meta.get("title") or "").strip()
        if not title:
            return None
        # GN titles conventionally end with " - Site Name"; trim a short tail
        head, sep, tail = title.rpartition(" - ")
        if sep and tail and len(tail) <= 30 and len(head) > 20:
            title = head
        description = (meta.get("description") or "").strip()
        if len(description) < 12:
            description = ""
        return {
            "title": title,
            "description": description,
            "author": "",
            "time_published": meta.get("published", ""),
            "article_id": "",
            "source_url": gn_url,
        }

    def _sitemap_seeds(self, source: SourceConfig, tracker: ProgressTracker, seeds: list[str], used: set[str], budget: int) -> None:
        """Harvest article URLs from sitemap.xml / news-sitemap.xml indexes.

        Sitemaps are the machine-readable URL index most outlets publish and
        can scale to thousands of pages per source.
        """
        host = _host_of(source.base_url).replace("www.", "")
        root = f"https://{host}"
        origin = source.base_url.rstrip("/")
        candidates: list[str] = []

        # 1) robots.txt Sitemap: directives (the site's own declaration)
        try:
            self._throttle.wait(f"{root}/robots.txt")
            robots = self._static_fetch(f"{root}/robots.txt")
            for line in (robots or "").splitlines():
                if line.lower().startswith("sitemap:"):
                    sitemap_url = line.split(":", 1)[1].strip()
                    if sitemap_url.startswith("http"):
                        candidates.append(sitemap_url)
        except Exception:
            pass

        # 2) conventional paths
        candidates += [
            f"{root}/sitemap.xml",
            f"{origin}/sitemap.xml",
            f"{root}/news-sitemap.xml",
            f"{root}/sitemap-news.xml",
            f"{root}/sitemap_index.xml",
            f"{root}/news/sitemap.xml",
        ]
        seen_candidates: set[str] = set()
        for candidate in candidates:
            if self._stop_event.is_set() or len(seeds) >= budget or candidate in seen_candidates:
                continue
            seen_candidates.add(candidate)
            tracker.set_status(source.name, "sitemaps", f"reading {candidate[:48]}")
            before = len(seeds)
            self._read_sitemap(candidate, seeds, used, budget, depth=0)
            if len(seeds) > before:
                break  # first productive sitemap is usually the right one

    def _fetch_gz_sitemap(self, url: str) -> str | None:
        """Fetch and decompress a gzipped sitemap (.gz)."""
        try:
            resp = requests.get(url, timeout=self.timeout, headers={"User-Agent": _USER_AGENT})
            resp.raise_for_status()
            return gzip.decompress(resp.content).decode("utf-8", errors="replace")
        except Exception as exc:
            _log.debug("gz sitemap fetch failed %s: %s", url, exc)
            return None

    def _read_sitemap(self, url: str, seeds: list[str], used: set[str], budget: int, depth: int) -> None:
        if depth > 3 or len(seeds) >= budget or self._stop_event.is_set():
            return
        try:
            self._throttle.wait(url)
            if url.endswith(".gz"):
                html = self._fetch_gz_sitemap(url)
            else:
                html = self._static_fetch(url)
        except Exception:
            return
        if not html or not is_xml(html):
            return
        try:
            soup = parse(html)
        except Exception:
            return
        locs = _unique_links([
            (tag.get_text() or "").strip()
            for tag in soup.find_all("loc")
            if (tag.get_text() or "").strip()
        ])
        nested: list[str] = []
        for loc in locs:
            path = urlparse(loc).path.lower()
            # index-of-sitemaps regardless of suffix (Reuters ends /?outputType=xml)
            if "sitemap" in path or "outboundfeeds" in loc.lower() or loc.endswith((".xml", ".gz")):
                if len(nested) < 12 and depth < 3:
                    nested.append(loc)
                continue
            key = _normalize_url_key(loc)
            if key in used:
                continue
            if any(pat in loc for pat in _SKIP_LINK_PATTERNS):
                continue
            if len(seeds) >= budget:
                break
            seeds.append(loc)
        # news/article/edition sitemaps beating generic aggregates keeps
        # harvested URLs on-topic (legacy test/archive pages live elsewhere)
        nested.sort(key=lambda u: ("news" not in u and "article" not in u, u))
        for nest in nested:
            if len(seeds) >= budget or self._stop_event.is_set():
                break
            self._read_sitemap(nest, seeds, used, budget, depth + 1)

    def _bfs_seeds(self, source: SourceConfig, tracker: ProgressTracker, seeds: list[str]) -> None:
        """Crawl section pages with BFS and harvest plausible article links."""
        if self.crawl_depth <= 0:
            return
        allowed = list(source.allowed_domains or [])
        visited = self._bfs_visited.setdefault(source.name, set())
        seed_keys: set[str] = {_normalize_url_key(s) for s in seeds}
        frontier: list[tuple[str, int]] = [(source.base_url, 0)]
        pages_visited = 0
        max_pages = 8  # Cap BFS at 8 pages
        while frontier and pages_visited < max_pages:
            if self._stop_event.is_set():
                break
            url, depth = frontier.pop(0)
            key = _normalize_url_key(url)
            if key in visited:
                continue
            visited.add(key)
            pages_visited += 1
            tracker.set_status(source.name, "crawling", f"depth {depth}: {url[:48]}")
            try:
                html = self._static_fetch(url)
            except Exception:
                continue
            if not html:
                continue
            soup = parse(html)
            for link in news_link_extractor(soup, url):
                link_key = _normalize_url_key(link)
                if link_key not in seed_keys:
                    seed_keys.add(link_key)
                    seeds.append(link)
            frontier_links: list[str] = []
            for anchor in soup.select("a[href]"):
                href = anchor.get("href") or ""
                if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
                    continue
                href = urljoin(url, href)
                parsed = urlparse(href)
                if parsed.scheme not in ("http", "https") or _is_google_news_url(href):
                    continue
                if allowed:
                    if not any(parsed.netloc == d or parsed.netloc.endswith("." + d) for d in allowed):
                        continue
                elif not _same_site(href, source.base_url):
                    continue
                path = parsed.path
                if not path or path.endswith(_STATIC_EXTS) or _looks_like_feed(href):
                    continue
                if any(pat in href for pat in _SKIP_LINK_PATTERNS):
                    continue
                frontier_links.append(href)
            if depth + 1 <= self.crawl_depth:
                for link in _unique_links(frontier_links):
                    if _normalize_url_key(link) in visited:
                        continue
                    frontier.append((link, depth + 1))

    def _collect_seed_urls(self, source: SourceConfig, tracker: ProgressTracker, used: set[str], time_budget: float = 60.0) -> list[str]:
        """RSS → sitemap harvest → BFS crawl → Google News last-resort.

        Staged discovery: stop when >= 2000 pending seeds. Run stages in order.
        """
        started = time.monotonic()
        seeds: list[str] = []
        seed_cap = 10000  # soft limit per source

        def _time_ok() -> bool:
            return (time.monotonic() - started) < time_budget and not self._stop_event.is_set()

        # Stage 1: RSS (discovered feeds, or the URL itself when it is a feed)
        tracker.set_status(source.name, "rss", "discovering feeds")
        for feed in self._discover_rss_feeds(source.base_url):
            if len(seeds) >= 2000 or not _time_ok():
                break
            urls, meta = self._urls_from_feed(feed)
            self._gn_meta.update(meta)
            for url in urls:
                if _normalize_url_key(url) in used or len(seeds) >= seed_cap:
                    continue
                seeds.append(url)
                if len(seeds) >= 2000:
                    break
        tracker.set_status(source.name, "seeding", f"{len(seeds)} URLs from RSS")

        # Stage 2: sitemap harvest — only if < 2000 seeds
        if len(seeds) < 2000 and _time_ok():
            self._sitemap_seeds(source, tracker, seeds, used, budget=min(seed_cap, self._cap_for(source) * 8))

        # Stage 3: BFS crawl — only if < 200 seeds after sitemaps
        if len(seeds) < 200 and _time_ok():
            self._bfs_seeds(source, tracker, seeds)

        # Stage 4: Google News — last resort, only if < 200 seeds
        if len(seeds) < 200 and _time_ok():
            tracker.set_status(source.name, "gn-fallback", "querying Google News")
            for feed in self._google_news_urls(source.base_url)[:5]:  # max 5 day-slices
                if len(seeds) >= 200 or not _time_ok():
                    break
                urls, meta = self._urls_from_feed(feed)
                if not urls:
                    break
                self._gn_meta.update(meta)
                for url in urls:
                    if _normalize_url_key(url) in used or len(seeds) >= seed_cap:
                        continue
                    seeds.append(url)

        out: list[str] = []
        seen_keys: set[str] = set()
        family = self._family_cores(source)
        for seed in seeds:
            key = _normalize_url_key(seed)
            if key in seen_keys or key in used:
                continue
            if not _is_google_news_url(seed) and _site_core(seed) not in family:
                continue
            seen_keys.add(key)
            out.append(seed)
        tracker.set_status(source.name, "seeding", f"{len(out)} seed URLs")
        return out

    # ── per-source pipeline ────────────────────────────────────────────
    def _process_source(self, source: SourceConfig) -> int:
        tracker = self.progress_tracker or ProgressTracker(None, [source])
        try:
            tracker.init_source(source.name)
            current = self._source_count(source.name)
            if self._target_reached() or current >= self._cap_for(source):
                tracker.set_status(source.name, "done", f"skipped ({current} already)")
                return current

            if self.console:
                self.console.print(f"[cyan]Source {source.name}: crawling {source.base_url}[/cyan]")

            # Discovery once: enqueue seed URLs into the persistent frontier.
            self._discover_and_enqueue(source, tracker)

            article_workers = self.article_concurrency
            total_fetched = 0
            cap = self._cap_for(source)

            # ── DB-backed continuous fetch loop ──
            while not self._stop_event.is_set():
                src_count = self._source_count(source.name)
                if self._target_reached() or src_count >= cap:
                    break

                # Claim a batch of URLs to fetch.
                batch = self.frontier.claim_batch(
                    limit=max(1, min(96, cap - src_count))
                )
                if not batch:
                    break  # frontier drained for now

                tracker.set_status(source.name, "fetching", f"claiming {len(batch)} URLs")
                fetched_any = self._fetch_and_record_batch(source, tracker, batch, article_workers)
                total_fetched += fetched_any
                if fetched_any == 0:
                    break  # nothing productive this round

            tracker.set_status(
                source.name,
                "done",
                f"{self.frontier.article_count(source.name)} articles",
            )
            return total_fetched
        except KeyboardInterrupt:
            self._stop_event.set()
            raise
        except Exception as exc:
            tracker.add_error(source.name)
            if self.console:
                self.console.print(f"[red]Error crawling {source.name}: {exc}[/red]")
            _log.exception("source error %s", source.name)
            return 0
        finally:
            tracker.set_status(
                source.name,
                "done",
                f"{self.frontier.article_count(source.name)} articles",
            )

    def _discover_and_enqueue(self, source: SourceConfig, tracker: ProgressTracker) -> None:
        """Run discovery once per source and enqueue candidate URLs into the frontier."""
        tracker.set_status(source.name, "seeding", "discovery")
        started = time.monotonic()
        time_budget = 60.0  # 60s hard budget per source

        seeds = self._collect_seed_urls(source, tracker, used=set(), time_budget=time_budget)

        for seed in seeds:
            if self._stop_event.is_set():
                break
            try:
                pub_date = None
                via = "discovery"
                if _is_google_news_url(seed):
                    via = "google-news"
                self.frontier.enqueue(seed, source.name, via=via, pub_date=pub_date)
            except Exception:
                _log.debug("failed to enqueue %s", seed)
        tracker.set_status(source.name, "seeding", f"{len(seeds)} enqueued")

    def _fetch_and_record_batch(self, source: SourceConfig, tracker: ProgressTracker, batch: list[dict], article_workers: int) -> int:
        """Fetch one batch of frontier URLs concurrently, recording results back to the frontier."""
        fetched_any = 0
        family = self._family_cores(source)
        domain = _host_of(source.base_url)
        for item in batch:
            canon = item.get("url_canon", "")
            canon_domain = canon.split("/", 1)[0] if canon else domain
            self._domain_stat(canon_domain, "discovered")

        def fetch_and_extract(item: dict) -> tuple[str, str, list[dict], float]:
            start = time.monotonic()
            url_canon = item["url_canon"]
            # Prefer the original URL (preserves www., scheme) over the normalized key.
            art_url = item.get("original_url") or item.get("url_canon") or ""
            if not art_url.startswith("http"):
                art_url = "https://" + art_url
            if _is_google_news_url(art_url):
                meta = self._gn_meta.get(art_url, {})
                real_url = _decode_google_news_token(art_url) or self._resolve_gn(art_url)
                if real_url and not _is_google_news_url(real_url):
                    if _site_core(real_url) not in family:
                        latency = time.monotonic() - start
                        self._domain_stat(domain, "latency", latency)
                        self._domain_stat(domain, "blocked")
                        return url_canon, "blocked", [], latency
                    method, records = self._fetch_article(real_url, source.name)
                    latency = time.monotonic() - start
                    self._domain_stat(domain, "latency", latency)
                    if records:
                        return url_canon, method, self._family_urls(records, real_url, family), latency
                rec = self._feed_meta_record(art_url, meta)
                if rec:
                    latency = time.monotonic() - start
                    self._domain_stat(domain, "latency", latency)
                    self._domain_stat(domain, "ok")
                    return url_canon, "gn-index", [rec], latency
                latency = time.monotonic() - start
                self._domain_stat(domain, "latency", latency)
                self._domain_stat(domain, "failed")
                return url_canon, "failed", [], latency
            method, records = self._fetch_article(art_url, source.name)
            latency = time.monotonic() - start
            self._domain_stat(domain, "latency", latency)
            if records:
                self._domain_stat(domain, "ok")
                return url_canon, method, self._family_urls(records, art_url, family), latency
            self._domain_stat(domain, "failed")
            return url_canon, method or "failed", [], latency

        with ThreadPoolExecutor(max_workers=article_workers, thread_name_prefix="art") as pool:
            futures: list[Future] = [pool.submit(fetch_and_extract, item) for item in batch]
            for fut in as_completed(futures):
                if self._stop_event.is_set():
                    break
                try:
                    url_canon, method, records, latency = fut.result()
                except Exception as exc:
                    _log.debug("article task failed: %s", exc)
                    self.frontier.mark_failed(url_canon)
                    continue
                if not method:
                    self.frontier.mark_failed(url_canon)
                    continue
                inserted_any = False
                for data in records:
                    if self._record_article(source, data, method):
                        fetched_any += 1
                        inserted_any = True
                    else:
                        self._domain_stat(domain, "duplicate")
                    if self._target_reached():
                        break
                if inserted_any:
                    self._domain_stat(domain, "fetched")
                # Mark the source URL as done once its records are processed.
                http_status = 200 if method == "gn-index" else None
                self.frontier.mark_done(url_canon, http_status)
                if self._target_reached():
                    break
        return fetched_any

    # ── backward-compatible wrapper (tests call this directly) ───────────
    def _fetch_seed_round(self, source: SourceConfig, tracker: ProgressTracker, seeds: list[str], article_workers: int) -> int:
        """Backward-compatible wrapper: enqueue seeds to frontier, then fetch+record."""
        for seed in seeds:
            try:
                self.frontier.enqueue(seed, source.name, via="discovery")
            except Exception:
                pass
        batch = [{"url_canon": _normalize_url_key(s), "source": source.name, "original_url": s} for s in seeds]
        return self._fetch_and_record_batch(source, tracker, batch, article_workers)

    def _fetch_article(self, art_url: str, source_name: str) -> tuple[str, list[dict]]:
        """Hybrid fetch: impersonation -> static -> playwright (with stealth)."""
        # 1. Try impersonation first (fast, TLS fingerprint)
        if self.impersonate:
            host = _host_of(art_url)
            if self.circuit_breaker.is_lane_a_only(host):
                return "", []
            if self.circuit_breaker.is_open(host):
                return "", []
            try:
                html = self._static_fetch(art_url)
                if html:
                    if len(html) > 2_000_000:
                        html = html[:2_000_000]
                    records = extract_article_data(parse(html), art_url, use_ldjson=True)
                    if records:
                        self.circuit_breaker.record(host, False)
                        return "impersonate", records
                    # Check if blocked (short body, missing article markup)
                    if len(html) < 2048:
                        self.circuit_breaker.record(host, True)
                        return "", []
            except Exception as exc:
                if "404" in str(exc) or "410" in str(exc):
                    self.circuit_breaker.record(host, False)
                    return "", []
                _log.debug("impersonation fetch failed for %s: %s", art_url, exc)
                self.circuit_breaker.record(host, True)

        # 2. Fallback: Try static requests (no impersonation)
        host = _host_of(art_url)
        if self.circuit_breaker.is_lane_a_only(host):
            return "", []
        try:
            html = fetch_static(art_url, timeout=self.timeout, retries=self.retries, proxies=None)
            if html:
                if len(html) > 2_000_000:
                    html = html[:2_000_000]
                records = extract_article_data(parse(html), art_url, use_ldjson=True)
                if records:
                    self.circuit_breaker.record(host, False)
                    return "static", records
                if len(html) < 2048:
                    self.circuit_breaker.record(host, True)
        except Exception as exc:
            if "404" in str(exc) or "410" in str(exc):
                self.circuit_breaker.record(host, False)
                return "", []
            self.circuit_breaker.record(host, True)

        # 3. Last resort: Playwright with stealth (probe-gated)
        if not self.playwright_fallback or not PLAYWRIGHT_AVAILABLE:
            return "", []
        if host in self._pw_disabled:
            return "", []
        if self.circuit_breaker.is_lane_a_only(host):
            return "", []
        # Only use Playwright if domain probe shows >=50% success
        if self.circuit_breaker.trip_count(host) >= 3:
            return "", []
        pw_html = fetch_with_playwright(art_url, self.playwright_cfg, source_name, self.console)
        if pw_html:
            records = extract_article_data(parse(pw_html), art_url, use_ldjson=True)
            if records:
                self._pw_fail[host] = 0
                self.circuit_breaker.record(host, False)
                return "playwright", records
        failures = self._pw_fail.get(host, 0) + 1
        self._pw_fail[host] = failures
        if failures >= self._pw_max_fail:
            self._pw_disabled.add(host)
            _log.info("playwright disabled for %s after %d failures", host, failures)
        self.circuit_breaker.record(host, True)
        return "", []

    def _resolve_gn(self, gn_url: str) -> str:
        """Resolve a Google News item URL to the real article URL (best effort)."""
        try:
            html = self._static_fetch(gn_url)
            if html:
                real = _resolve_google_news_url(html, gn_url)
                if real:
                    return real
        except Exception:
            pass
        return gn_url

    # ── async fetch (Phase 1-B) ─────────────────────────────────────────────
    async def _fetch_article_async(
        self,
        art_url: str,
        source_name: str,
        session_mgr: _AsyncSessionManager,
        token_bucket: _TokenBucket,
        global_sem: asyncio.Semaphore,
        host_sem: asyncio.Semaphore,
    ) -> tuple[str, list[dict], float]:
        """Async hybrid fetch: impersonation -> static -> playwright (last resort)."""
        start = time.monotonic()
        host = _host_of(art_url)

        async def _fetch_with_session(session: Any, url: str) -> tuple[str | None, str | None]:
            """Fetch with an async session, returning (html, status_str)."""
            try:
                async with global_sem:
                    async with host_sem:
                        await token_bucket.acquire()
                        try:
                            resp = await session.get(
                                url,
                                timeout=(self.connect_timeout, self.total_timeout),
                            )
                        except Exception as exc:
                            msg = str(exc)
                            if "404" in msg or "410" in msg:
                                return None, "gone"
                            if "429" in msg or "503" in msg:
                                token_bucket.backoff()
                                return None, "blocked"
                            _log.debug("async fetch error for %s: %s", url, exc)
                            return None, "error"
                        status = getattr(resp, "status_code", 200)
                        if status >= 400:
                            if status in (404, 410):
                                return None, "gone"
                            if status in (429, 503):
                                token_bucket.backoff()
                                return None, "blocked"
                            return None, "blocked"
                        token_bucket.success()
                        return resp.text, "ok"
            except Exception as exc:
                _log.debug("async fetch exception for %s: %s", url, exc)
                return None, "error"

        # 1. Try impersonation via async session
        if self.impersonate:
            try:
                session = await session_mgr.get_session(host)
                html, status = await _fetch_with_session(session, art_url)
                if html:
                    records = extract_article_data(parse(html), art_url, use_ldjson=True)
                    if records:
                        return "impersonate-async", records, time.monotonic() - start
                if status == "gone":
                    return "", [], time.monotonic() - start
            except Exception as exc:
                _log.debug("async impersonation fetch failed for %s: %s", art_url, exc)

        # 2. Fallback: static requests via async session (no impersonation)
        try:
            session = await session_mgr.get_session(host)
            html, status = await _fetch_with_session(session, art_url)
            if html:
                records = extract_article_data(parse(html), art_url, use_ldjson=True)
                if records:
                    return "static-async", records, time.monotonic() - start
            if status == "gone":
                return "", [], time.monotonic() - start
        except Exception as exc:
            if "404" in str(exc) or "410" in str(exc):
                return "", [], time.monotonic() - start
            _log.debug("async static fetch failed for %s: %s", art_url, exc)

        # 3. Last resort: Playwright (sync, run in executor)
        if not self.playwright_fallback or not PLAYWRIGHT_AVAILABLE:
            return "", [], time.monotonic() - start
        if host in self._pw_disabled:
            return "", [], time.monotonic() - start

        loop = asyncio.get_event_loop()
        try:
            pw_html = await loop.run_in_executor(
                None,
                lambda: fetch_with_playwright(art_url, self.playwright_cfg, source_name, self.console),
            )
            if pw_html:
                records = extract_article_data(parse(pw_html), art_url, use_ldjson=True)
                if records:
                    self._pw_fail[host] = 0
                    return "playwright-async", records, time.monotonic() - start
        except Exception as exc:
            _log.debug("async playwright fetch failed for %s: %s", art_url, exc)
        failures = self._pw_fail.get(host, 0) + 1
        self._pw_fail[host] = failures
        if failures >= self._pw_max_fail:
            self._pw_disabled.add(host)
            _log.info("playwright disabled for %s after %d failures", host, failures)

        # Fallback: run sync _fetch_article in executor (uses monkeypatchable fetch_static)
        loop = asyncio.get_event_loop()
        try:
            method, records = await loop.run_in_executor(
                None, lambda: self._fetch_article(art_url, source_name)
            )
            if records:
                return method, records, time.monotonic() - start
        except Exception as exc:
            _log.debug("sync fallback fetch failed for %s: %s", art_url, exc)

        return "", [], time.monotonic() - start

    def _read_articles_from_db(self) -> list[dict]:
        """Read all articles from the durable articles table (post-run)."""
        return self.frontier.read_all_articles()


def crawl_news_sources(
    sources: list[dict | SourceConfig],
    max_articles: int = 100_000,
    max_articles_per_source: int = 1_000,
    max_workers: int = 8,
    article_concurrency: int = 16,
    crawl_depth: int = 2,
    crawl_delay: float = 1.0,
    checkpoint_path: str | None = ".news_checkpoint.json",
    checkpoint_interval: int = 25,
    proxy_pool: list[str] | None = None,
    proxy_strategy: str = "round_robin",
    impersonate: str | bool | None = None,
    timeout: int = 30,
    retries: int = 3,
    export_format: str | None = "csv",
    output_path: str | None = "1_scraping/exports/news_articles.csv",
    console: Console | None = None,
    resume: bool | None = None,
    playwright_headless: bool = True,
    playwright_fallback: bool = True,
    playwright_stealth: bool = True,
    playwright_persistent: bool = False,
    playwright_context_storage: str | None = None,
    captcha_timeout_sec: int = 300,
    max_age_days: int = 30,
    db_path: str | Path | None = None,
    db_dsn: str | None = None,
) -> list[dict]:
    """Crawl multiple news sources concurrently and return collected records.

    When ``resume`` is ``None`` and *checkpoint_path* exists, the crawl
    automatically resumes from that checkpoint (crash-safe reruns).
    """
    if resume is None:
        resume = bool(checkpoint_path and Path(checkpoint_path).exists())
    engine = NewsCrawlEngine(
        sources=sources,
        max_articles=max_articles,
        max_articles_per_source=max_articles_per_source,
        max_workers=max_workers,
        article_concurrency=article_concurrency,
        crawl_depth=crawl_depth,
        crawl_delay=crawl_delay,
        checkpoint_path=checkpoint_path,
        checkpoint_interval=checkpoint_interval,
        proxy_pool=proxy_pool,
        proxy_strategy=proxy_strategy,
        impersonate=impersonate,
        timeout=timeout,
        retries=retries,
        export_format=export_format,
        output_path=output_path,
        console=console,
        resume=resume,
        playwright_headless=playwright_headless,
        playwright_fallback=playwright_fallback,
        playwright_stealth=playwright_stealth,
        playwright_persistent=playwright_persistent,
        playwright_context_storage=playwright_context_storage,
        captcha_timeout_sec=captcha_timeout_sec,
        max_age_days=max_age_days,
        db_path=db_path or db_dsn,
        db_dsn=db_dsn,
    )
    return engine.run()


__all__ = [
    "CSV_FIELDS",
    "Frontier",
    "PLAYWRIGHT_AVAILABLE",
    "NewsCrawlEngine",
    "PlaywrightConfig",
    "ProgressTracker",
    "SourceConfig",
    "crawl_news_sources",
    "extract_article_data",
    "fetch_with_playwright",
    "news_link_extractor",
    "print_live_progress",
]
