#!/usr/bin/env python3
"""Harvest a large volume of news article records from publisher feeds and news sitemaps.

Feed items and news-sitemap entries already carry title + date + URL, so each record
costs a fraction of one HTTP request instead of a full page fetch. That is what makes a
100k target reachable inside a short window.

The export is step 1's single readable file pair — one record per line, identical headers —
written by `supescrapper.readable.split_readable`:

  supescrapper --harvest --sources-file 1_scraping/sources/sources.txt --target 100000 \
      -o 1_scraping/exports/harvested.csv      # -> harvested.accepted.csv + harvested.rejected.csv
  python 1_scraping/harvest_100k.py --domains 1_scraping/sources/sources.txt --target 100000
  python 1_scraping/harvest_100k.py --domains 1_scraping/sources/sources.txt --target 100000 --slug-titles  # resume + deeper fill
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse, urljoin

try:
    from curl_cffi import requests as creq
except ImportError as exc:  # optional extra: pip install "supescrapper[impersonate]"
    raise ImportError(
        'harvest needs curl_cffi — install it with: pip install "supescrapper[impersonate]"'
    ) from exc

from . import config, readable

IMPERSONATE = "chrome124"
CONVENTIONAL = (
    "/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml", "/news-sitemap.xml",
    "/sitemap-news.xml", "/news/sitemap.xml", "/sitemap.xml.gz", "/news-sitemap.xml.gz",
    "/arc/outboundfeeds/news-sitemap/?outputType=xml",
    "/rss", "/feed", "/rss.xml", "/feed.xml", "/index.xml", "/atom.xml",
)
CHILD_PRIORITY = ("news", "article", "story", "post")
# Publisher feeds whose paths cannot be derived from the homepage or robots.txt.
# Wrong paths are harmless: they 404 and cost one request.
FEED_OVERRIDES = {
    "bbc": ("https://feeds.bbci.co.uk/news/rss.xml", "https://feeds.bbci.co.uk/news/world/rss.xml",
            "https://feeds.bbci.co.uk/news/uk/rss.xml", "https://feeds.bbci.co.uk/sport/rss.xml",
            "https://feeds.bbci.co.uk/news/business/rss.xml", "https://feeds.bbci.co.uk/technology/rss.xml",
            "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
            "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
            "https://feeds.bbci.co.uk/news/politics/rss.xml", "https://feeds.bbci.co.uk/world_service/rss.xml"),
    "cnn": ("https://rss.cnn.com/rss/edition.rss", "https://rss.cnn.com/rss/cnn_topstories.rss",
            "https://rss.cnn.com/rss/cnn_world.rss", "https://rss.cnn.com/rss/cnn_tech.rss",
            "https://rss.cnn.com/rss/cnn_latest.rss"),
    "nytimes": ("https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
                "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
                "https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml",
                "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"),
    "washingtonpost": ("https://feeds.washingtonpost.com/rss/national", "https://feeds.washingtonpost.com/rss/world",
                       "https://feeds.washingtonpost.com/rss/business/technology"),
    "theguardian": ("https://www.theguardian.com/international/rss", "https://www.theguardian.com/au/rss",
                    "https://www.theguardian.com/us/rss", "https://www.theguardian.com/uk/rss"),
    "cbsnews": ("https://www.cbsnews.com/latest/rss/main", "https://www.cbsnews.com/latest/rss/world",
                "https://www.cbsnews.com/latest/rss/tech"),
    "nbcnews": ("https://feeds.nbcnews.com/nbcnews/public/news", "https://feeds.nbcnews.com/nbcnews/public/world"),
    "npr": ("https://feeds.npr.org/1001/rss.xml", "https://feeds.npr.org/1003/rss.xml", "https://feeds.npr.org/1008/rss.xml"),
    "aljazeera": ("https://www.aljazeera.com/xml/rss/all.xml",),
    "sky": ("https://news.sky.com/feed/rss",),
    "independent": ("https://www.independent.co.uk/news/rss",),
    "telegraph": ("https://www.telegraph.co.uk/news/national/rss.xml",),
    "foxnews": ("https://moxie.foxnews.com/google-publisher/latest.xml", "https://moxie.foxnews.com/google-publisher/politics.xml"),
    "cnbc": ("https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",),
    "abcnews": ("https://feeds.abcnews.com/abcnews/topstories",),
    "time": ("https://feeds.feedburner.com/time/topstories",),
    "newsweek": ("https://www.newsweek.com/rss",),
    "politico": ("https://rss.politico.com/politics-news.xml",),
    "theverge": ("https://www.theverge.com/rss/index.xml",),
    "techcrunch": ("https://techcrunch.com/feed/",),
    "ars": ("https://feeds.arstechnica.com/arstechnica/index",),
    "engadget": ("https://www.engadget.com/rss.xml",),
    "gizmodo": ("https://gizmodo.com/rss",),
    "cnet": ("https://www.cnet.com/rss/news/",),
    "zdnet": ("https://www.zdnet.com/feed/",),
    "ndtv": ("https://feeds.feedburner.com/ndtvnews-top-stories",),
    "timesofindia": ("https://timesofindia.feedsportal.com/c/33039/f/533965/index.rss",),
    "hindustantimes": ("https://www.hindustantimes.com/feeds/rss/india-news/rssfeed.xml",),
    "indianexpress": ("https://indianexpress.com/feed/",),
    "thehindu": ("https://www.thehindu.com/news/national/feeder/default.rss",),
    "scmp": ("https://www.scmp.com/rss/91/feed",),
    "france24": ("https://www.france24.com/en/rss",),
    "dw": ("https://rss.dw.com/rdf/rss-en-all",),
    "euronews": ("https://www.euronews.com/rss",),
    "lemonde": ("https://www.lemonde.fr/rss/une.xml",),
    "rte": ("https://www.rte.ie/feeds/rss/?index=/news/",),
    "irishtimes": ("https://www.irishtimes.com/cmlink/news-1.1317626/rss.xml",),
    "cbc": ("https://www.cbc.ca/webfeed/rss/rss-canada", "https://www.cbc.ca/webfeed/rss/rss-world"),
    "globalnews": ("https://globalnews.ca/feed/",),
    "globeandmail": ("https://www.theglobeandmail.com/feeds/rss/world/"),
    "nzherald": ("https://www.nzherald.co.nz/arc/rss/NEWS/NZHERALDWORLD/",),
    "stuff": ("https://www.stuff.co.nz/rss",),
    "smh": ("https://www.smh.com.au/rss/world", "https://www.smh.com.au/rss/national"),
    "theage": ("https://www.theage.com.au/rss/world",),
    "news": ("https://www.news.com.au/feed/",),
    "channelnewsasia": ("https://www.channelnewsasia.com/api/v1/rss-outbound-feed?_format=xml",),
    "straitstimes": ("https://www.straitstimes.com/news/world/rss.xml",),
    "japantimes": ("https://www.japantimes.co.jp/feed/",),
    "koreaherald": ("https://www.koreaherald.com/common/rss.php?m=news",),
    "dawn": ("https://www.dawn.com/feed/",),
    "tribune": ("https://tribune.com.pk/feed/latest",),
    "arabnews": ("https://www.arabnews.com/rss",),
    "gulfnews": ("https://gulfnews.com/rss",),
    "khaleejtimes": ("https://www.khaleejtimes.com/rss"),
    "middleeasteye": ("https://www.middleeasteye.net/rss"),
    "thenational": ("https://www.thenationalnews.com/arc/rss/tnp-world/",),
    "premiumtimesng": ("https://www.premiumtimesng.com/feed",),
    "vanguardngr": ("https://www.vanguardngr.com/feed/",),
    "punchng": ("https://punchng.com/feed/",),
    "news24": ("https://www.news24.com/News24/RSS",),
    "iol": ("https://www.iol.co.za/feed/rss/news?1",),
    "nation": ("https://nation.com.pk/rss",),
    "kyivindependent": ("https://kyivindependent.com/feed/",),
    "jpost": ("https://www.jpost.com/Rss/RssFeedsHeadlines.aspx",),
    "timesofisrael": ("https://www.timesofisrael.com/feed/",),
    "rferl": ("https://www.rferl.org/rss",),
    "voanews": ("https://www.voanews.com/z/539/rss.xml",),
    "propublica": ("https://www.propublica.org/feeds/propublica/main",),
    "huffpost": ("https://feeds.huffingtonpost.com/uxxv",),
    "businessinsider": ("https://feeds.feedburner.com/typepad/aByN",),
    "axios": ("https://www.axios.com/index.xml",),
    "vox": ("https://www.theverge.com/rss/index.xml",),
    "thestar": ("https://www.thestar.com.my/feed/",),
    "sun": ("https://www.thesun.co.uk/feed/",),
    "mirror": ("https://www.mirror.co.uk/rss/",),
    "metro": ("https://www.metro.co.uk/feed.rss",),
    "dailymail": ("https://www.dailymail.co.uk/home/index.rss",),
    "express": ("https://www.express.co.uk/feed/worldarticles",),
    "nypost": ("https://nypost.com/feed/",),
    "reuters": (),
}
TLD_TWO_PART = {"co", "com", "org", "net", "gov", "ac", "edu", "or", "ne", "in", "go", "mil", "fi", "no"}


# ── normalisation ──────────────────────────────────────────────────────────
def site_core(value: str) -> str:
    host = urlparse(value).netloc if "://" in value else value
    host = (host.split(":")[0] or "").lower()
    parts = [p for p in host.split(".") if p]
    if not parts:
        return ""
    if len(parts) >= 3 and parts[-2] in TLD_TWO_PART:
        parts = parts[-3:]
    elif len(parts) >= 2:
        parts = parts[-2:]
    return ".".join(parts)


def url_key(url: str) -> str:
    p = urlparse(url)
    host = (p.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = unquote(p.path or "/").rstrip("/") or "/"
    return f"{host}{path}"


def title_hash(title: str, date: str) -> str:
    norm = " ".join((title or "").lower().split())
    return hashlib.sha1(f"{norm}|{(date or '')[:10]}".encode("utf-8", "ignore")).hexdigest()


def clean(text: str) -> str:
    text = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&#39;", "'"),
                 ("&quot;", '"'), ("&nbsp;", " "), ("&#8217;", "'"), ("&#8211;", "-")):
        text = text.replace(a, b)
    return " ".join(text.split())


def slug_title(url: str) -> str:
    path = urlparse(url).path
    segs = [s for s in path.split("/") if s and not re.fullmatch(r"\d{1,6}|\d{4}-\d{2}(-\d{2})?", s)]
    if not segs:
        return ""
    slug = re.sub(r"\.(html?|amp|aspx?)$", "", segs[-1])
    words = [w for w in re.split(r"[-_]+", unquote(slug)) if len(w) > 1]
    words = [w for w in words if not re.fullmatch(r"[0-9a-f]{8,}|[a-z]\d{3,}|\d+", w)]
    if len(words) < 4:
        return ""
    return " ".join(w[:1].upper() + w[1:] for w in words)[:160]


# ── parsers (regex over raw text: faster than DOM on multi-MB files) ───────
RE_URL = re.compile(r"<url(?:\s[^>]*)?>(.*?)</url>", re.S | re.I)
RE_NEWS = re.compile(r"<news:news(?:\s[^>]*)?>(.*?)</news:news>", re.S | re.I)
RE_ITEM = re.compile(r"<item(?:\s[^>]*)?>(.*?)</item>", re.S | re.I)
RE_ENTRY = re.compile(r"<entry(?:\s[^>]*)?>(.*?)</entry>", re.S | re.I)
RE_SITEMAP = re.compile(r"<sitemap(?:\s[^>]*)?>(.*?)</sitemap>", re.S | re.I)
RE_LOC = re.compile(r"<(?:news:)?loc(?:\s[^>]*)?>(.*?)</(?:news:)?loc>", re.S | re.I)
RE_NTITLE = re.compile(r"<news:title(?:\s[^>]*)?>(.*?)</news:title>", re.S | re.I)
RE_NDATE = re.compile(r"<news:publication_date(?:\s[^>]*)?>(.*?)</news:publication_date>", re.S | re.I)
RE_LASTMOD = re.compile(r"<lastmod(?:\s[^>]*)?>(.*?)</lastmod>", re.S | re.I)
RE_PUBDATE = re.compile(r"<pubDate(?:\s[^>]*)?>(.*?)</pubDate>", re.S | re.I)
RE_ATOMDATE = re.compile(r"<(?:published|updated)(?:\s[^>]*)?>(.*?)</(?:published|updated)>", re.S | re.I)
RE_DESC = re.compile(r"<(?:description|summary)>(.*?)</(?:description|summary)>", re.S | re.I)
RE_CREATOR = re.compile(r"<(?:dc:creator|name)>(.*?)</(?:dc:creator|name)>", re.S | re.I)
RE_TITLE = re.compile(r"<title(?:\s[^>]*)?>(.*?)</title>", re.S | re.I)
RE_LINK = re.compile(r"<link(?:\s[^>]*)?>(.*?)</link>", re.S | re.I)
RE_LINK_HREF = re.compile(r"<link[^>]*href=[\"']([^\"']+)[\"']", re.I)
RE_ALT = re.compile(
    r"<link[^>]+rel=[\"']alternate[\"'][^>]*?type=[\"']([^\"']*)[\"'][^>]*?href=[\"']([^\"']+)[\"'][^>]*?>"
    r"|<link[^>]+href=[\"']([^\"']+)[\"'][^>]*?type=[\"']([^\"']*)[\"'][^>]*?>",
    re.I,
)


def _text(pattern: re.Pattern, blob: str) -> str:
    m = pattern.search(blob)
    return clean(m.group(1)) if m else ""


def is_index(text: str) -> bool:
    head = text[:3000].lower()
    return "<sitemapindex" in head


def parse_sitemap(text: str, allow_slug: bool) -> list[dict]:
    titled, plain = [], []
    for block in RE_URL.findall(text):
        loc = _text(RE_LOC, block)
        if not loc:
            continue
        news = RE_NEWS.search(block)
        if news:
            title = _text(RE_NTITLE, news.group(1))
            date = _text(RE_NDATE, news.group(1)) or _text(RE_LASTMOD, block)
            if title:
                titled.append({"url": loc, "title": title, "date": date,
                               "desc": _text(RE_DESC, block), "author": _text(RE_CREATOR, block)})
                continue
        date = _text(RE_LASTMOD, block)
        title = slug_title(loc) if allow_slug else ""
        if title:
            plain.append({"url": loc, "title": title, "date": date, "desc": "", "author": ""})
    return titled if titled else plain


def parse_feed(text: str) -> list[dict]:
    recs = []
    for block in RE_ITEM.findall(text):
        title, link = _text(RE_TITLE, block), _text(RE_LOC, block) or _text(RE_LINK, block)
        if title and link:
            recs.append({"url": link, "title": title, "date": _text(RE_PUBDATE, block),
                         "desc": _text(RE_DESC, block), "author": _text(RE_CREATOR, block)})
    if recs:
        return recs
    for block in RE_ENTRY.findall(text):
        title = _text(RE_TITLE, block)
        href = RE_LINK_HREF.search(block)
        link = href.group(1) if href else _text(RE_LINK, block)
        if title and link:
            recs.append({"url": link, "title": title, "date": _text(RE_ATOMDATE, block),
                         "desc": _text(RE_DESC, block), "author": _text(RE_CREATOR, block)})
    return recs


def overrides_for(core: str) -> tuple:
    """Feed overrides keyed on the registrable core or any of its labels."""
    out: list[str] = []
    labels = [core] + core.split(".")
    for label in labels:
        if label in FEED_OVERRIDES:
            out += list(FEED_OVERRIDES[label])
    return tuple(dict.fromkeys(out))


def hrefs_of_interest(html: str, base: str) -> list[str]:
    """Sitemap/feed URLs advertised anywhere in the homepage markup."""
    out: list[str] = []
    for m in re.finditer(r"""["']([^"']{4,300}?)["']""", html):
        href = m.group(1)
        low = href.lower()
        if not (".xml" in low or ".rss" in low or "sitemap" in low or "/feed" in low or ".atom" in low):
            continue
        if low.startswith(("http://", "https://", "/")):
            out.append(urljoin(base, href))
    uniq: list[str] = []
    seen: set[str] = set()
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq[:20]


def discover_feeds(html: str, base: str) -> list[str]:
    out: list[str] = []
    for m in RE_ALT.finditer(html):
        mime, href = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        if not href:
            continue
        ml = (mime or "").lower()
        if "rss" in ml or "atom" in ml or "xml" in ml or "rss" in href.lower() or "feed" in href.lower():
            out.append(urljoin(base, href.strip()))
    uniq: list[str] = []
    seen: set[str] = set()
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq[:30]


# ── pacing + fetching ──────────────────────────────────────────────────────
class Pacer:
    """Shared per-host minimum interval so parallel coroutines stay polite."""

    def __init__(self, interval: float):
        self.interval = interval
        self.next_at: dict[str, float] = {}

    async def wait(self, host: str):
        now = time.monotonic()
        due = self.next_at.get(host, 0.0)
        if now < due:
            await asyncio.sleep(due - now)
        self.next_at[host] = max(now, due) + self.interval


class Fetcher:
    def __init__(self, sem: asyncio.Semaphore, pacer: Pacer, hard_deadline: float, timeout: float):
        self.sem = sem
        self.pacer = pacer
        self.end = time.monotonic() + hard_deadline
        self.timeout = timeout
        self.session: object | None = None
        self.requests = 0
        self.bytes = 0
        self.status_hist: dict[int, int] = {}

    def left(self) -> float:
        return max(0.0, self.end - time.monotonic())

    async def get(self, url: str, max_bytes: int = 14_000_000, text: bool = False) -> str:
        """Fetch *url*. With ``text=False`` only an XML body is accepted.

        The XML test is what makes a soft-404 (CNN answers 1.09 MB of HTML for a bad sitemap path)
        cost nothing instead of poisoning the parser - but it also rejected plain-text
        `robots.txt`, which never starts with `<`. Measured before this flag existed: cnn.com,
        bbc.com and apnews.com all finished with 0 records, and the sitemaps that would have
        yielded them (`www.cnn.com/sitemap/news.xml`: 202 news titles,
        `www.bbc.co.uk/sitemaps/https-sitemap-uk-news-1.xml`: 983) were advertised *only* in
        robots.txt, so they were never even seen.
        """
        left = self.left()
        if left < 1.0:
            return ""
        host = urlparse(url).netloc
        async with self.sem:
            await self.pacer.wait(host)
            if self.session is None:
                self.session = creq.AsyncSession(impersonate=IMPERSONATE)
            self.requests += 1
            try:
                resp = await self.session.get(url, timeout=min(self.timeout, max(2.0, left)),
                                              allow_redirects=True)
                code = getattr(resp, "status_code", 0)
                self.status_hist[code] = self.status_hist.get(code, 0) + 1
                if code != 200:
                    return ""
                raw = bytes(resp.content)[:max_bytes]
            except Exception:
                self.status_hist[-1] = self.status_hist.get(-1, 0) + 1
                return ""
        self.bytes += len(raw)
        if raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except Exception:
                return ""
        if not text:
            head = raw[:200].lstrip()
            if not (head[:1] == b"<" or b"<?xml" in head):
                return ""
        return raw.decode("utf-8", "ignore")

    async def close(self):
        if self.session is not None:
            try:
                await self.session.close()
            except Exception:
                pass


# ── deduplicated store ────────────────────────────────────────────────────
EXPORT_FIELDS = ["source_name", "article_url", "title", "description", "author",
                 "time_published", "scraped_at", "method"]

_EXPORT_QUERY = (
    "SELECT source,article_url,title,description,author,time_published,scraped_at,method "
    "FROM articles ORDER BY source, time_published DESC"
)


def _usable_record(row: dict) -> bool:
    """Stage 2 can only build a contract row from a titled, dated record."""
    return bool((row.get("title") or "").strip() and (row.get("time_published") or "").strip())


class Store:
    def __init__(self, path: str, per_domain: int, buffered: int = 400):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS articles(url_key TEXT PRIMARY KEY, tkey TEXT NOT NULL, "
            "source TEXT NOT NULL, article_url TEXT NOT NULL, title TEXT NOT NULL, description TEXT, "
            "author TEXT, time_published TEXT, scraped_at TEXT, method TEXT)"
        )
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_tkey ON articles(tkey)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS done(domain TEXT PRIMARY KEY, added INTEGER, reason TEXT)")
        self.conn.execute("BEGIN")
        self.urls = {r[0] for r in self.conn.execute("SELECT url_key FROM articles")}
        self.tkeys = {r[0] for r in self.conn.execute("SELECT tkey FROM articles")}
        self.conn.execute("COMMIT")
        self.total = len(self.urls)
        self.per_domain = per_domain
        self.per_src: dict[str, int] = {}
        self.buffered = buffered
        self.pending = 0
        self._tx = False

    def finished(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT domain FROM done")}

    def mark_done(self, domain: str, added: int, reason: str):
        self.conn.execute("INSERT OR REPLACE INTO done(domain,added,reason) VALUES(?,?,?)", (domain, added, reason))

    def add(self, source: str, item: dict, method: str) -> int:
        url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        if not url.startswith("http") or not title:
            return 0
        if self.per_src.get(source, 0) >= self.per_domain:
            return 0
        k = url_key(url)
        th = title_hash(title, item.get("date") or "")
        if k in self.urls or th in self.tkeys:
            return 0
        self.urls.add(k)
        self.tkeys.add(th)
        self.per_src[source] = self.per_src.get(source, 0) + 1
        self.total += 1
        if not self._tx:
            self.conn.execute("BEGIN IMMEDIATE")
            self._tx = True
        self.conn.execute(
            "INSERT OR IGNORE INTO articles VALUES(?,?,?,?,?,?,?,?,?,?)",
            (k, th, source, url[:1200], title[:400], (item.get("desc") or "")[:600],
             (item.get("author") or "")[:120], (item.get("date") or "")[:40],
             datetime.now(timezone.utc).isoformat(), method),
        )
        self.pending += 1
        if self.pending >= self.buffered:
            self.flush()
        return 1

    def flush(self):
        if self._tx:
            self.conn.execute("COMMIT")
            self._tx = False
            self.pending = 0

    def counts(self) -> dict:
        return dict(self.per_src)

    def export(self, path: str) -> dict:
        """Write the readable pair `path.accepted.csv` / `path.rejected.csv`, one record per line.

        A metadata record is accepted when it carries both a title and a publication date — the two
        columns the next stage needs. A row missing either goes to the rejected file with its
        `method` still attached, which names the sitemap or feed it came from and is therefore the
        information a deeper discovery pass needs.
        """
        self.flush()
        rows = (dict(zip(EXPORT_FIELDS, tup)) for tup in self.conn.execute(_EXPORT_QUERY))
        return readable.split_readable(rows, EXPORT_FIELDS, _usable_record, path)

    def export_json(self, path: str) -> int:
        self.flush()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        rows = [dict(zip(EXPORT_FIELDS, r)) for r in self.conn.execute(_EXPORT_QUERY)]
        Path(path).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        return len(rows)


# ── per-domain harvest ─────────────────────────────────────────────────────
async def harvest(domain: str, store: Store, sem, pacer: Pacer, cfg, stats: dict,
                  sink=None) -> tuple[str, int, str]:
    """Harvest one publisher. With *sink*, every newly accepted record is also handed to
    ``await sink(source, item, method)`` as it is found, so a consumer can start working on
    records while discovery is still running ([pipeline.py](pipeline.py))."""
    core = site_core(domain)
    src = domain
    before = store.per_src.get(src, 0)
    f = Fetcher(sem, pacer, cfg.domain_deadline, cfg.timeout)
    roots = [f"https://{domain}", f"https://www.{domain}"]

    async def emit(items, method) -> int:
        n = 0
        for it in items:
            url = (it.get("url") or "").strip()
            if not url.startswith("http"):
                continue
            c = site_core(url)
            if c != core and core not in c and c not in core:
                stats["offsite"] += 1
                continue
            if store.add(src, it, method):
                n += 1
                stats["added"] += 1
                stats["by_method"][method] = stats["by_method"].get(method, 0) + 1
                if sink is not None:
                    await sink(src, it, method)
        return n

    async def consume(url: str, depth: int):
        text = await f.get(url)
        if not text:
            return
        low = text[:3000].lower()
        if "<sitemapindex" in low:
            children = RE_SITEMAP.findall(text)
            locs = [clean(m.group(1)) for m in
                    [RE_LOC.search(b) for b in children] if m]
            locs = [l for l in locs if l.startswith("http")]
            locs.sort(key=lambda u: (not any(k in u.lower() for k in CHILD_PRIORITY), len(u)))
            stats["indexes"] += 1
            for child in locs[: cfg.children if depth == 0 else min(cfg.children, 12)]:
                if f.left() < 4:
                    break
                await consume(child, depth + 1)
            return
        if "<urlset" in low:
            stats["sitemaps"] += 1
            await emit(parse_sitemap(text, cfg.slug_titles), "sitemap" if depth == 0 else f"sitemap{depth}")
        elif "<rss" in low or "<feed" in low:
            stats["feeds"] += 1
            await emit(parse_feed(text), "feed")

    # homepage: robots sitemaps + declared feeds + advertised sitemap links
    candidates: list[str] = []
    for root in roots:
        robots = await f.get(f"{root}/robots.txt", max_bytes=300_000, text=True)
        if robots:
            for line in robots.splitlines():
                if line[:8].lower() == "sitemap:":
                    cand = line.split(":", 1)[1].strip()
                    if cand.startswith("http"):
                        candidates.append(cand)
            break
    for root in roots:
        page = await f.get(f"{root}/", max_bytes=1_500_000)
        if page:
            candidates += discover_feeds(page, root)
            candidates += hrefs_of_interest(page, root)
            break
    for root in roots[:2]:
        candidates += [root + p for p in CONVENTIONAL]
    candidates += list(overrides_for(core))

    ordered: list[str] = []
    seen: set[str] = set()
    for u in candidates:
        u = u.strip()
        if u and u not in seen:
            seen.add(u)
            ordered.append(u)
    ordered.sort(key=lambda u: (0 if ("news" in u.lower() or "sitemap" in u.lower()) else 1, len(u)))

    for u in ordered:
        if f.left() < 3 or store.total >= cfg.target * 1.02:
            break
        if store.per_src.get(src, 0) >= cfg.per_domain:
            break
        await consume(u, 0)

    store.flush()
    await f.close()
    added = store.per_src.get(src, 0) - before
    top_status = max(f.status_hist.items(), key=lambda kv: kv[1], default=(0, 0))[0] if f.status_hist else 0
    reason = "ok" if added else (f"http{top_status}" if top_status else "empty")
    return src, added, reason, f.requests


def load_domains(entries: list[str]) -> list[str]:
    """Hosts from files and/or bare hosts, de-duplicated to one entry per registrable core."""
    domains: list[str] = []
    for entry in entries:
        path = Path(entry)
        if path.exists():
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        elif re.search(r"\.(txt|csv|list|lst)$", entry.lower()) or ("/" in entry and "://" not in entry) or "\\" in entry:
            raise FileNotFoundError(f"domain list not found: {entry}")
        else:
            lines = [entry]        # bare host or URL
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            host = urlparse(line if "//" in line else "https://" + line).netloc or line
            host = host.replace("www.", "").lower()
            if host:
                domains.append(host)
    domains = list(dict.fromkeys(domains))
    by_core: dict[str, str] = {}
    for d in domains:
        by_core.setdefault(site_core(d), d)
    if len(by_core) < len(domains):
        print(f"[{time.strftime('%H:%M:%S')}] core-dedup: {len(domains)} hosts -> {len(by_core)} publishers", flush=True)
    return list(by_core.values())


async def main_async(cfg) -> int:
    domains = load_domains(cfg.domains)

    store = Store(cfg.db, cfg.per_domain)
    if cfg.redo:
        store.conn.execute("DELETE FROM done")
    done = store.finished()
    todo = [d for d in domains if d not in done]
    random.Random(cfg.seed).shuffle(todo)
    print(f"[{time.strftime('%H:%M:%S')}] start domains={len(domains)} todo={len(todo)} "
          f"resume_total={store.total} target={cfg.target} wall={cfg.wall_clock/60:.0f}min", flush=True)

    sem = asyncio.Semaphore(cfg.inflight)
    pacer = Pacer(cfg.host_interval)
    stats = {"added": 0, "offsite": 0, "indexes": 0, "sitemaps": 0, "feeds": 0, "by_method": {}}
    overall_end = time.monotonic() + cfg.wall_clock
    active: dict[str, dict] = {}
    requests_total = 0

    async def worker(domain: str):
        nonlocal requests_total
        if store.total >= cfg.target * 1.02 or time.monotonic() > overall_end - 20:
            return
        t0 = time.monotonic()
        try:
            name, added, reason, reqs = await harvest(domain, store, sem, pacer, cfg, stats)
            requests_total += reqs
            store.mark_done(name, added, reason)
            active[name] = {"added": added, "reason": reason, "secs": round(time.monotonic() - t0, 1), "req": reqs}
            print(f"[{time.strftime('%H:%M:%S')}] {name:27s} +{added:5d} {reason:9s} "
                  f"{round(time.monotonic()-t0,1):5}s req={reqs:3d} total={store.total}", flush=True)
        except Exception as exc:
            print(f"[{time.strftime('%H:%M:%S')}] {domain:27s} ERROR {type(exc).__name__}:{str(exc)[:70]}", flush=True)

    async def heartbeat():
        last = 0
        while True:
            await asyncio.sleep(30)
            total = store.total
            el = cfg.wall_clock - max(0.0, overall_end - time.monotonic())
            rate = total / max(1.0, el)
            need = max(0, cfg.target - total)
            eta = need / rate / 60 if rate > 0 else -1
            print(f"[{time.strftime('%H:%M:%S')}] HEARTBEAT total={total} need={need} rate={rate:.1f}/s "
                  f"eta={eta:.1f}min requests={requests_total} "
                  f"methods={json.dumps(stats['by_method'])} wall_left={(overall_end-time.monotonic())/60:.1f}min", flush=True)
            if total == last and total > 0:
                print(f"[{time.strftime('%H:%M:%S')}] NOTE no growth since last heartbeat", flush=True)
            last = total

    hb = asyncio.create_task(heartbeat())
    for i in range(0, len(todo), cfg.concurrency):
        if store.total >= cfg.target * 1.02 or time.monotonic() > overall_end - 20:
            break
        batch = todo[i:i + cfg.concurrency]
        await asyncio.gather(*(worker(d) for d in batch))
        store.flush()
    hb.cancel()
    store.flush()

    total = store.total
    print(f"\n[{time.strftime('%H:%M:%S')}] finished total={total} target={cfg.target} "
          f"stats={json.dumps({k: v for k, v in stats.items() if k != 'by_method'})} methods={json.dumps(stats['by_method'])}",
          flush=True)
    top = sorted(store.counts().items(), key=lambda kv: -kv[1])[:20]
    print("top sources:", ", ".join(f"{d}:{n}" for d, n in top), flush=True)
    zero = [d for d, a in active.items() if a["added"] == 0]
    print(f"zero-yield domains ({len(zero)}):", ", ".join(sorted(zero))[:1500], flush=True)
    if cfg.csv and total:
        res = store.export(cfg.csv)
        for kind in ("accepted", "rejected"):
            p = Path(res[f"{kind}_path"])
            lines = readable.lines_in(p)
            print(f"[{time.strftime('%H:%M:%S')}] exported {res[kind].rows:,} {kind} records -> {p} "
                  f"({lines:,} lines, one-record-per-line={lines == res[kind].rows + 1})", flush=True)
    if getattr(cfg, "json", None) and total:
        n = store.export_json(cfg.json)
        print(f"[{time.strftime('%H:%M:%S')}] exported {n} records -> {cfg.json}", flush=True)
    store.conn.close()
    return total


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser()
    p.add_argument("--domains", nargs="+", default=[config.default("1_scraping/sources/sources.txt")])
    p.add_argument("--target", type=int, default=100_000)
    p.add_argument("--wall-clock", type=float, default=5400)
    p.add_argument("--domain-deadline", type=float, default=120.0)
    p.add_argument("--timeout", type=float, default=9.0)
    p.add_argument("--children", type=int, default=60)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--inflight", type=int, default=96)
    p.add_argument("--host-interval", type=float, default=0.12)
    p.add_argument("--per-domain", type=int, default=12000)
    p.add_argument("--slug-titles", action="store_true")
    p.add_argument("--redo", action="store_true", help="clear the finished-domain ledger and re-harvest")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--db", default=config.default("1_scraping/ledgers/harvest_100k.db"))
    p.add_argument("--csv", default=config.default("1_scraping/exports/harvested.csv"),
                   help="base name for the readable accepted/rejected pair ('' to skip)")
    p.add_argument("--json", default=None, help="also export records as a JSON array")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Harvest according to *argv* (or ``sys.argv``) and return the record count."""
    cfg = parse_args(argv)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(main_async(cfg))


if __name__ == "__main__":
    main()
