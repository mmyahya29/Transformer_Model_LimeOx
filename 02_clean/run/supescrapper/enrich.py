"""Stage 2 of the volume pipeline: fetch the article pages that the harvester only indexed.

[harvest.py](harvest.py) turns feed and sitemap *metadata* into records at ~3 records per HTTP
request and never opens an article page. That is why `description` was empty on 96.9% of the gold
corpus and why there was no body text anywhere. This module does the missing half: it reads the
nine-column contract written by `1_scraping/preprocess_articles.ipynb`, fetches each article URL once, and
recovers the body text and the page summary.

Measured on one 600-row / 112-publisher sample drawn evenly from `articles_cli_100k_gold.csv`
(logs `smoke3.log`, ledgers `enrich_smoke{1,2,3}.db`), 2026-10-28:

* the HTTP tier alone: 345 of 586 rows ok, 343 descriptions recovered, mean body 3,988 chars,
  3.49 rows/s - curl_cffi with a rotating TLS fingerprint, no browser needed
* plus the headless-Chromium retry tier: 427 ok (84.9% of the 503 rows it reached before its
  wall-clock budget), 425 descriptions, mean body 4,001 chars. The browser won 49 of 124
  retries and cost 3x the wall clock (3.49 -> 1.14 rows/s), so it is a *tail* tool: `--pw-max`
  caps its budget and `--retry-states failed,thin` runs it over the residual in a second pass
* latency, not blocking, is what costs rows: the HTTP tier's error histogram over the sample was
  52 `Timeout` + 18 `ConnectionError` against 6 `http-403` and 5 `SSLError`. A host that does not
  resolve, or answers 404, will not render in a browser either, so those skip the retry tier
  (`playwright_skipped_dead_host`)
* ld+json `articleBody` is only ever a *tie-breaker*: the body is the concatenation of every
  prose block on the page (`all-p`), because keeping just the densest container is what produced
  a 5th-percentile article of 859 chars in the 109k corpus. Measured on 522 live pages / 196
  publishers re-fetched from that corpus (`extraction_v2b_probe.log`, 2026-10-29), the same bytes
  through the old and new extractor: mean body 3,641 -> 4,095 chars, median 2,969 -> 3,354,
  p5 647 -> 799, one-paragraph rows 16.9% -> 9.2%, 360 rows richer against 57 thinner, and
  extraction got *cheaper* (84.0 -> 62.6 ms/page). Two guards keep that recall honest: a
  furniture classifier that lets the nearest deciding wrapper win (so a comment thread or a
  "read also" module is excluded but a story split across two siblings is not), and a floor that
  re-admits every prose block when filtering would drop more than half of the page's text -
  without it `npr.org`, which puts its whole story in `<div id="transcript">`, lost 3,342 chars.
* the headline is taken from the page, not trusted from the feed: ld+json `headline`, then
  `og:title`, then `twitter:title`, then the h1/h2/h3 ranked by position, then `<title>` split
  on the site-name separator. Feed titles are kept when they are at least `MIN_TITLE_CHARS`
  long, and a kicker like "Health" is overwritten. Headline coverage on the same 522-page
  sample: 100.0% (490 from ld+json, 27 og:title, 3 h1, 1 h2, 1 `<title>`), recorded per row in
  `page_title` / `title_source`.
* `fetch_with_playwright` from [news_crawler.py](news_crawler.py) is deliberately not used: its
  CAPTCHA detector fires in headless mode and skips the host, which cost 11 of 12 pilot hosts.
  This module drives bare Chromium, in its own thread pool, and requires the Proactor event loop
  (`asyncio.create_subprocess_exec` is not implemented on WindowsSelectorEventLoop - measured:
  241 of 241 browser attempts died with `launch-failed:NotImplementedError`)
* pages are decoded with the charset they declare, never an assumed UTF-8: assuming it destroyed
  every cp1252 publisher's accents and quotes in the first smoke export

Usage - pass A (fast, HTTP only) over the last 30 days, then pass B (browser) over the residual:

    supescrapper --enrich --enrich-csv 2_preprocessing/exports/articles_cli_100k_gold.csv \
        --enrich-db 1_scraping/ledgers/enrich_30d.db \
        --enrich-max-age 30 --enrich-concurrency 60 --enrich-pw-slots 0 -o 1_scraping/exports/articles_enriched_30d.csv
    supescrapper --enrich --enrich-db 1_scraping/ledgers/enrich_30d.db --enrich-retry-states failed,thin \
        --enrich-pw-slots 3 --enrich-pw-max 4000 -o 1_scraping/exports/articles_enriched_30d.csv

Or directly: `python -m supescrapper.enrich --csv ... --db ... --out ...` (`--help` for all knobs).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import csv
import functools
import gzip
import html as html_lib
import json
import random
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, UnicodeDammit
from curl_cffi import requests as creq

from . import config
from . import readable

CONTRACT_COLS = ["article_id", "article_url", "source", "source_url", "title", "description",
                 "author", "time_published", "time_scraped"]

ENRICH_COLS = ["body_text", "body_chars", "body_paras", "page_title", "title_source",
               "description_source", "image_url", "canonical_url", "content_source",
               "http_status", "fetch_method", "enrich_state", "attempts", "error", "fetched_at"]

EXPORT_COLS = CONTRACT_COLS + ENRICH_COLS

IMPERSONATIONS = ["chrome131", "chrome124", "chrome136", "safari18_0", "firefox135"]

NOISE_TAGS = ("script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form",
              "iframe", "button", "figcaption", "figure", "link", "meta")
SENT_SPLIT = re.compile(r"[.!?](?:\s|$|[”\"')\]])")
BOILERPLATE = re.compile(
    r"(cookie|subscribe|sign\s?up|sign\s?in|log\s?in|log\s?out|create (?:an? )?(?:free )?account"
    r"|newsletter|all rights reserved|follow us|advertis|click here|read more"
    r"|related (?:stories|articles)|your browser|terms of (?:use|service)|privacy policy"
    r"|get breaking news|javascript appears|enable javascript|trusted source|preferred source"
    r"|saved items|download (?:the|our) app|this article appeared first on|copyright"
    r"|add\s+\S+\s+on\s+google|audio player ready|for similar content"
    r"|share this (?:article|story)|email this (?:article|story)"
    # tails measured in the delivered corpus that the list above did not name (tail_furniture_audit.log)
    r"|ad\s?[- ]?blocker|gift article|offer is currently unavailable|may earn a commission"
    r"|distributed by tribune|(?:this|these) (?:article|story) originally appeared"
    r"|this (?:article|story) (?:was|has been) (?:generated|translated)"
    r"|fue traducida del ing|used all of your"
    # second audit over the *repaired* corpus (4_labeling/logs/tail_texts_full.log): credit lines,
    # syndication rights notices and newsletter CTAs in the languages the corpus actually carries.
    r"|contributed to this report"
    r"|will be updated throughout the day"
    r"|you can reach (?:staff )?(?:writer|reporter|editor) "
    r"|apnews\.com/hub|ap fact checks here|for more ap \w+ stories"
    r"|be the first to know when news breaks|get the admissions edge|haz que tu cv destaque)", re.I)

# Furniture that runs *longer* than a footer and shorter than an article: wire-service rights and
# funding notices, the affiliate disclosure, and a live-score ticker line. A paragraph of prose can
# mention a commission or a funded programme, so these are exact shapes, not words, and the strip
# only applies them under its own character cap (strip_boilerplate.MAX_DISCLOSURE_CHARS).
DISCLOSURE = re.compile(
    r"(tous droits de reproduction|our editors independently choose"
    r"|coverage receives (?:financial )?support"
    r"|(?:the )?associated press receives financial support"
    r"|is solely responsible for (?:all|this) content|responsable de todo el contenido"
    r"|^\d{1,2}:\d{2} \S.{0,38} - \S.{0,38}$)", re.I)

# Whole class/id tokens, because `comments-off` is a layout flag and `accredited` is not a
# credit line. Walking up from a block, the *nearest* wrapper that matches either list decides:
# `<div class="article-body">` inside `<div class="with-related">` is prose, and a `<p>` under
# `<div class="comments">` is not. That guard is why the whole-document <p> sweep is safe.
# "transcript" is deliberately absent: npr.org puts its whole story in <div id="transcript">, and
# filtering it out turned a 3,844-character article into 502 characters (extraction_v2_probe.log).
FURNITURE_TOKENS = frozenset({
    "comment", "comments", "commento", "disclaimer", "related", "recommend",
    "recommended", "recommendations", "newsletter", "signup", "sign", "subscribe", "byline",
    "credit", "credits", "correction", "corrections", "share", "social", "promo", "promotion",
    "advert", "ads", "adsense", "gallery", "slideshow", "toc", "pagination", "menu",
    "breadcrumb", "breadcrumbs", "pullquote", "poll", "quiz", "widget", "sidebar"})
CONTENT_TOKENS = frozenset({"article", "articlebody", "story", "storybody", "body", "entry",
                            "entrycontent", "content", "text", "paragraph", "post", "prose",
                            "lead", "copy", "main"})
SPLIT_TOKENS = re.compile(r"[^a-z0-9]+")

# Recall beats precision on this corpus: when the furniture walk would throw away most of the
# page's prose, the sweep runs again without it and the row says so in `content_source`.
MIN_KEPT_RATIO = 0.5

# Tags that may sit *inside* a <div> and still let that div count as a paragraph. A div holding a
# <p>, <ul> or <article> is a wrapper, not a block of prose.
INLINE_CHILDREN = ("a", "strong", "em", "span", "i", "b", "u", "abbr", "cite", "code", "sup",
                   "sub", "br", "small", "time", "mark", "q")

MIN_BLOCK_CHARS = 25          # shorter than this and it is a label, not a paragraph
MIN_SENTENCE_BLOCK = 60       # a block with no sentence-ending punctuation must reach this
MIN_TITLE_CHARS = 12          # below this the "headline" is a kicker, a section name or an error
MAX_TITLE_CHARS = 300
TITLE_SPLIT = re.compile(r"\s[|｜–—]\s|\s-\s|\s\*\s")   # "<headline> - <site>" style <title> tags


# A host that does not resolve, or a page that is simply gone, will not render in a browser either.
UNRESOLVED = re.compile(r"DNS|resolve|nodename|getaddrinfo|EAI_", re.I)

_PW_ARGS = ["--disable-blink-features=AutomationControlled", "--disable-dev-shm-usage",
            "--no-sandbox", "--disable-web-security",
            "--disable-features=IsolateOrigins,site-per-process"]
_PW_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
          "Chrome/131.0.0.0 Safari/537.36")
_PW_HOLDER: list = []
_PW_LOCK = threading.Lock()
_PW_LOCAL = threading.local()


# ── time helpers ───────────────────────────────────────────────────────────
def parse_utc(value: str):
    txt = (value or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def age_days(published: str, scraped: str) -> float | None:
    p, s = parse_utc(published), parse_utc(scraped)
    if p is None or s is None:
        return None
    return (s - p).total_seconds() / 86400.0


# ── content extraction ─────────────────────────────────────────────────────
def _clean(text: str) -> str:
    """Decode residual entities and collapse whitespace, including the U+00A0 a `&nbsp;` becomes.

    bs4 already decodes one layer, so an entity surviving into the text means the page
    double-encoded it. Measured before the fix: 16 of 458 descriptions and 7 of 427 bodies in
    the 600-row smoke export, and 71 of 9,516 `ok` rows (0.75%) in the live 30-day ledger -
    mostly `&nbsp;`, plus `&rsquo;` and the Spanish accented forms.
    """
    return " ".join(html_lib.unescape(text).split())


def _meta(soup, *selectors) -> str:
    for sel in selectors:
        tag = soup.select_one(sel)
        if tag is not None:
            val = (tag.get("content") or tag.get("href") or tag.get_text() or "").strip()
            if val:
                return val
    return ""


def _ld_blocks(soup) -> list[dict]:
    blocks = []
    for tag in soup.find_all("script"):
        if "application/ld+json" not in (tag.get("type") or "").lower():
            continue
        try:
            data = json.loads(tag.get_text() or "{}")
        except Exception:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                blocks.append(item)
                for key in ("@graph", "mainEntityOfPage", "publisher"):
                    nested = item.get(key)
                    if isinstance(nested, list):
                        stack.extend([n for n in nested if isinstance(n, dict)])
                    elif isinstance(nested, dict):
                        stack.append(nested)
    return blocks


def _is_furniture(tag) -> bool:
    """True when the nearest class-bearing wrapper is a comments/related/promo box, not the story."""
    node = tag
    for _ in range(4):
        if node is None:
            return False
        cls = node.get("class") or []
        if isinstance(cls, str):
            cls = cls.split()
        tokens = {t for handle in list(cls) + [str(node.get("id") or "").lower(), node.name or ""]
                  for t in SPLIT_TOKENS.split(handle) if t}
        if tokens & FURNITURE_TOKENS:
            return True
        if tokens & CONTENT_TOKENS:
            return False
        node = node.parent
    return False


def _prose(tag) -> bool:
    """A <div> counts as a paragraph only if everything inside it is text or inline markup."""
    if tag.name == "p":
        return True
    for child in tag.children:
        name = getattr(child, "name", None)
        if name is not None and name not in INLINE_CHILDREN:
            return False
    return True


def _paragraphs(container) -> tuple[list[str], list[str]]:
    """(story blocks, every prose block) under *container*, in document order.

    The old rule scored containers and kept only the densest one, which is why the 109k-body corpus
    has a 5th-percentile article of 859 characters: a story split across two sibling <div>s, or
    whose lead paragraphs sit outside `<article>`, lost everything but the winner. Taking *all* <p>
    (plus text-only <div> blocks, which several publishers use per paragraph) recovers the rest,
    and the furniture walk is what keeps the comment thread out of the first list. Both lists come
    out of one pass so the recall floor in `extract_content` costs nothing extra.
    """
    kept, every, seen_k, seen_a = [], [], set(), set()
    for tag in container.find_all(["p", "div"]):
        if not _prose(tag):
            continue
        t = _clean(tag.get_text(" ", strip=True))
        if len(t) < MIN_BLOCK_CHARS or BOILERPLATE.search(t) or DISCLOSURE.search(t):
            continue
        if not SENT_SPLIT.search(t) and len(t) < MIN_SENTENCE_BLOCK:
            continue
        key = t[:80].lower()
        if key not in seen_a:
            seen_a.add(key)
            every.append(t)
        if key in seen_k or _is_furniture(tag):
            continue
        seen_k.add(key)
        kept.append(t)
    return kept, every


def _title_candidate(text: str) -> str:
    """Normalise a headline and reject the ones that are clearly not a headline."""
    t = _clean(text or "").strip(" \t\r\n-–—|:·")
    if len(t) < MIN_TITLE_CHARS or len(t) > MAX_TITLE_CHARS:
        return ""
    if BOILERPLATE.search(t):
        return ""
    return t


def _heading_titles(soup) -> list[tuple[str, str]]:
    """(source, text) for every h1/h2/h3, best first: <article> beats the rest of the page.

    Read before the noise sweep, because plenty of publishers wrap the headline in
    `<header class="article-header">` - decomposing <header> first would delete the h1.
    """
    found = []
    for rank, name in enumerate(("h1", "h2", "h3")):
        for tag in soup.find_all(name):
            t = _title_candidate(tag.get_text(" ", strip=True))
            if not t:
                continue
            in_article = tag.find_parent("article") is not None
            found.append((f"page-{name}", t, in_article, rank, len(t)))
    found.sort(key=lambda x: (not x[2], x[3], -min(x[4], 120)))
    return [(src, text) for src, text, _a, _r, _l in found]


def extract_title(soup, url: str, blocks: list[dict]) -> tuple[str, str]:
    """The page's own headline and where it came from.

    Preference order, each step skipped when its candidate fails `_title_candidate`: ld+json
    `headline`, `og:title`, `twitter:title`, `<h1>`, `<h2>`, `<h3>`, then the `<title>` tag with
    the site-name suffix split off. ld+json and og: first because they are the publisher's own
    declaration of the headline; h1..h3 carry the page text when the metadata is a section name.
    """
    for item in blocks:
        head = item.get("headline")
        head = head.get("value") if isinstance(head, dict) else head
        t = _title_candidate(head if isinstance(head, str) else "")
        if t:
            return t, "page-ld+json"
    for sel, src in (("meta[property='og:title']", "page-og:title"),
                     ("meta[name='twitter:title']", "page-twitter:title")):
        t = _title_candidate(_meta(soup, sel))
        if t:
            return t, src
    for src, text in _heading_titles(soup)[:8]:
        return text, src
    tag = soup.title.string if soup.title else ""
    parts = [p.strip() for p in TITLE_SPLIT.split(tag or "") if _title_candidate(p)]
    if parts:
        return _title_candidate(parts[0]) or max(parts, key=len), "page-title-tag"
    return "", "none"


def extract_content(html: str, url: str) -> dict:
    """Recover headline + body text + page summary. Returns the fields of one enrichment record.

    Metadata and ld+json are read *before* the noise-tag sweep: `<script>`, `<meta>` and
    `<link>` are exactly where those live, so decomposing first silently lost every summary - and
    so did the `<h1>` of every page that puts its headline inside a `<header>`.
    """
    res = {"body_text": "", "body_chars": 0, "body_paras": 0, "title": "", "title_source": "none",
           "description": "", "description_source": "none", "image_url": "", "canonical_url": "",
           "content_source": "none", "ld_published": ""}
    if not html or len(html) < 400:
        return res
    soup = BeautifulSoup(html, "lxml")

    res["canonical_url"] = _meta(soup, "link[rel='canonical']", "meta[property='og:url']")
    img = _meta(soup, "meta[property='og:image']", "meta[name='twitter:image']")
    res["image_url"] = urljoin(url, img) if img else ""
    desc = _meta(soup, "meta[property='og:description']", "meta[name='description']",
                 "meta[name='twitter:description']")
    if desc:
        res["description"], res["description_source"] = _clean(desc), "page-meta"

    blocks = _ld_blocks(soup)
    res["title"], res["title_source"] = extract_title(soup, url, blocks)
    ld_lines, ld_chars = [], 0
    for item in blocks:
        body = item.get("articleBody")
        if isinstance(body, str):
            # Split before cleaning: `articleBody` carries its paragraph breaks as newlines, and
            # _clean() collapses all whitespace, so cleaning first flattened every paragraph into
            # one line and reported a 4,000-character story as a single paragraph.
            lines = [t for t in (_clean(part) for part in body.split("\n")) if t]
            if sum(len(x) for x in lines) > ld_chars:
                ld_lines, ld_chars = lines, sum(len(x) for x in lines)
        if not desc and item.get("description"):
            res["description"] = _clean(str(item["description"]))[:600]
            res["description_source"] = "ld+json"
        for key in ("datePublished", "dateModified"):
            if item.get(key) and not res["ld_published"]:
                res["ld_published"] = str(item[key])

    for tag in soup(list(NOISE_TAGS)):
        tag.decompose()

    kept, every = _paragraphs(soup)
    p_chars = sum(len(x) for x in kept)
    source = "all-p"
    if sum(len(x) for x in every) * MIN_KEPT_RATIO > p_chars:
        kept, p_chars, source = every, sum(len(x) for x in every), "all-p-loose"
    if ld_chars > p_chars:
        # Structured data is the publisher's own copy of the story and is usually the fuller of
        # the two; when it is not, the DOM sweep wins rather than a truncated JSON string.
        res.update(body_text="\n".join(ld_lines), body_chars=ld_chars, body_paras=len(ld_lines),
                   content_source="ld+json:articleBody")
    elif kept:
        res.update(body_text="\n".join(kept), body_chars=p_chars, body_paras=len(kept),
                   content_source=source)
    return res


# ── fetch tiers ────────────────────────────────────────────────────────────
def pw_fetch(url: str, nav_timeout: int = 25000, settle_ms: int = 1500):
    """Bare headless Chromium, one browser per worker thread.

    Returns (status, html, error). Not `news_crawler.fetch_with_playwright`: that wrapper
    bails as soon as its CAPTCHA detector fires in headless mode, which cost 11 of 12 pilot hosts.
    """
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # pragma: no cover - optional dependency
        return 0, "", f"playwright-unavailable:{type(exc).__name__}"
    with _PW_LOCK:
        holder = getattr(_PW_LOCAL, "holder", None)
        if holder is None:
            try:
                pw = sync_playwright().start()
                browser = pw.chromium.launch(headless=True, args=_PW_ARGS)
                context = browser.new_context(user_agent=_PW_UA,
                                              viewport={"width": 1366, "height": 900},
                                              locale="en-US")
                holder = {"pw": pw, "browser": browser, "context": context}
                _PW_LOCAL.holder = holder
                _PW_HOLDER.append(holder)
            except Exception as exc:
                return 0, "", f"launch-failed:{type(exc).__name__}"
    try:
        page = holder["context"].new_page()
    except Exception as exc:
        return 0, "", f"page-failed:{type(exc).__name__}"
    try:
        resp = page.goto(url, wait_until="domcontentloaded", timeout=nav_timeout)
        page.wait_for_timeout(settle_ms)
        html = page.content()
        status = getattr(resp, "status", None)
        return (int(status) if status else 200), html, ""
    except Exception as exc:
        return 0, "", f"{type(exc).__name__}:{str(exc)[:80]}"
    finally:
        try:
            page.close()
        except Exception:
            pass


def pw_close():
    with _PW_LOCK:
        for holder in _PW_HOLDER:
            for key in ("context", "browser"):
                try:
                    holder[key].close()
                except Exception:
                    pass
            try:
                holder["pw"].stop()
            except Exception:
                pass
        _PW_HOLDER.clear()


def decode_html(raw: bytes) -> str:
    """Bytes to text using the charset the page declares, never an assumed UTF-8.

    The 600-row smoke pass proved the cost of assuming: every cp1252 publisher came back with
    Spanish accents and English smart quotes destroyed.
    """
    if raw[:2] == b"\x1f\x8b":                      # some hosts gzip regardless of Accept-Encoding
        try:
            raw = gzip.decompress(raw)
        except Exception:
            return ""
    return UnicodeDammit(raw).unicode_markup


class HttpFetcher:
    """One AsyncSession and one pacing ledger per *host*; shard workers share it.

    A single sequential worker per host measured 0.16 rows/s per host (pass A: 21,444 rows in
    37.8 min over 231 hosts) because each request waits 2-4 s for latency. Sharding a host's
    queue across workers multiplies that, and the pacing ledger stays shared so the host still
    sees at most one request per `interval`.
    """

    def __init__(self, pacer_interval: float, timeout: float, max_bytes: int = 4_000_000):
        self.interval = pacer_interval
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.session = None
        self.next_at: dict[str, float] = {}
        self.slot_lock = asyncio.Lock()
        self.requests = 0
        self.bytes = 0

    async def _pace(self, host: str):
        # Reserve a slot inside the lock, then sleep *outside* it: holding the lock across the
        # sleep would serialise the shard workers and undo the whole point of sharding.
        async with self.slot_lock:
            due = max(self.next_at.get(host, 0.0), time.monotonic())
            self.next_at[host] = due + self.interval
        wait = due - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)

    async def get(self, url: str):
        """Returns (status, html, error)."""
        host = urlparse(url).netloc
        try:
            if self.session is None:
                self.session = creq.AsyncSession(impersonate=random.choice(IMPERSONATIONS))
            await self._pace(host)
            self.requests += 1
            # curl's own timeout is per-phase, so a server that drips bytes keeps the request alive
            # forever: at the end of a 109k-body run two processes sat on 35 ESTABLISHED + 90
            # CLOSE_WAIT sockets for 40 min, which held `busy["scraping"]` above zero so the
            # pipeline's drain() never returned and the export never ran. A wall-clock cap makes the
            # row fail instead of the run hang.
            resp = await asyncio.wait_for(
                self.session.get(url, timeout=self.timeout, allow_redirects=True),
                self.timeout * 2)
            status = int(getattr(resp, "status_code", 0))
            raw = bytes(resp.content or b"")[: self.max_bytes]
            self.bytes += len(raw)
            if status != 200:
                return status, "", f"http-{status}"
            return status, decode_html(raw), ""
        except Exception as exc:
            name = type(exc).__name__
            if "SSL" in name or "Connection" in name or "Proxy" in name:
                # A poisoned session keeps failing; a fresh one rotates the TLS fingerprint.
                await self.reset_session()
            return 0, "", f"{name}:{str(exc)[:80]}"

    async def reset_session(self):
        if self.session is not None:
            try:
                await self.session.close()
            except Exception:
                pass
        self.session = None


# ── ledger ─────────────────────────────────────────────────────────────────
SCHEMA = """
CREATE TABLE IF NOT EXISTS pages(
  url_key TEXT PRIMARY KEY,
  article_id TEXT, article_url TEXT, source TEXT, source_url TEXT, title TEXT,
  description TEXT, author TEXT, time_published TEXT, time_scraped TEXT,
  body_text TEXT, body_chars INTEGER DEFAULT 0, body_paras INTEGER DEFAULT 0,
  page_title TEXT, title_source TEXT,
  description_source TEXT, image_url TEXT, canonical_url TEXT, content_source TEXT,
  http_status INTEGER, fetch_method TEXT, enrich_state TEXT DEFAULT 'new',
  attempts INTEGER DEFAULT 0, error TEXT, fetched_at TEXT
);
"""

# Kept out of SCHEMA because an index is built over a column the migration may not have added yet.
INDEXES = ("CREATE INDEX IF NOT EXISTS idx_state ON pages(enrich_state)",
           "CREATE INDEX IF NOT EXISTS idx_source ON pages(source)")

# `CREATE TABLE IF NOT EXISTS` cannot add a column to a ledger written by an older build, and a
# resume run would otherwise die mid-flight on `no column named page_title`.
def _migrate(conn) -> None:
    have = {r[1] for r in conn.execute("PRAGMA table_info(pages)")}
    for col in EXPORT_COLS + ["url_key"]:
        if col in have:
            continue
        # A counter added as plain NULL would poison `attempts=attempts+1` for every old row.
        default = " DEFAULT 0" if col in ("body_chars", "body_paras", "attempts", "http_status") else ""
        conn.execute(f"ALTER TABLE pages ADD COLUMN {col} TEXT{default}")


class Ledger:
    def __init__(self, path: str, commit_every: int = 500):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=10000")
        self.conn.executescript(SCHEMA)
        _migrate(self.conn)
        for stmt in INDEXES:
            self.conn.execute(stmt)
        self.commit_every = commit_every
        self.pending_writes = 0
        self.lock = threading.Lock()

    def seed(self, rows: list[dict]):
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            for r in rows:
                self.conn.execute(
                    "INSERT OR IGNORE INTO pages(url_key,article_id,article_url,source,source_url,"
                    "title,description,author,time_published,time_scraped,enrich_state) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?, 'new')",
                    (r["url_key"], r["article_id"], r["article_url"], r["source"], r["source_url"],
                     r["title"], r["description"], r["author"], r["time_published"], r["time_scraped"]))
            self.conn.execute("COMMIT")

    def record(self, url_key: str, fields: dict, state: str):
        cols = {**fields, "enrich_state": state,
                "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        sets = ", ".join(f"{k}=?" for k in cols)
        vals = list(cols.values()) + [url_key]
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute(f"UPDATE pages SET {sets}, attempts=attempts+1 WHERE url_key=?", vals)
            self.conn.execute("COMMIT")
        self.pending_writes += 1

    def counts(self) -> dict:
        return dict(self.conn.execute("SELECT enrich_state, COUNT(*) FROM pages GROUP BY enrich_state"))

    def checkpoint(self):
        """The WAL holds full page bodies, so trim it every few hundred writes."""
        with self.lock:
            self.pending_writes = 0
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass

    def yield_by_source(self, top: int = 20, min_rows: int = 4) -> list[tuple]:
        return self.conn.execute(
            "SELECT source, COUNT(*), SUM(CASE WHEN body_chars>=500 THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN description_source!='none' THEN 1 ELSE 0 END), AVG(body_chars) "
            "FROM pages GROUP BY source HAVING COUNT(*)>=? ORDER BY COUNT(*) DESC LIMIT ?",
            (min_rows, top)).fetchall()

    def export(self, path: str, where: str = "") -> dict:
        """Write the step's readable pair: `path.accepted.csv` + `path.rejected.csv`.

        *where* filters rows, e.g. ``"enrich_state!='new'"`` to export only what was actually
        fetched. A row is accepted when it carries a body the extractor stood behind
        (`enrich_state='ok'`, i.e. `body_chars >= --min-body` at fetch time). Everything else — thin,
        blocked, failed and the unfetched `new` backlog — goes to the rejected file with its
        `http_status`, `error` and `attempts` still in the row, because that file is the pool the
        next run re-scrapes. Both files hold one record per line and the identical header, so the
        pair can be concatenated, diffed or opened in a spreadsheet without a translation step.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cur = self.conn.execute(f"SELECT {','.join(EXPORT_COLS)} FROM pages "
                                f"{f'WHERE {where}' if where else ''} "
                                "ORDER BY source, time_published DESC")

        def stream():
            while True:
                chunk = cur.fetchmany(2000)
                if not chunk:
                    break
                for tup in chunk:
                    yield dict(zip(EXPORT_COLS, tup))

        return readable.split_readable(stream(), EXPORT_COLS,
                                       lambda r: (r.get("enrich_state") or "") == "ok", path)

    def close(self):
        try:
            self.conn.commit()
            self.conn.close()
        except Exception:
            pass


# ── engine ─────────────────────────────────────────────────────────────────
def load_contract(path: Path, max_age_days: float, limit: int) -> tuple[list[dict], dict]:
    rows, skipped = [], {"filtered_age": 0, "no_url": 0, "bad_header": 0}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CONTRACT_COLS if c not in (reader.fieldnames or [])]
        if missing:
            skipped["bad_header"] = 1
            raise SystemExit(f"{path.name} is not the nine-column contract; missing {missing}")
        for rec in reader:
            url = (rec.get("article_url") or "").strip()
            if not url.startswith("http"):
                skipped["no_url"] += 1
                continue
            age = age_days(rec.get("time_published", ""), rec.get("time_scraped", ""))
            if max_age_days and age is not None and age > max_age_days:
                skipped["filtered_age"] += 1
                continue
            sp = urlparse(url)
            rows.append({"url_key": f"{sp.netloc.lower()}{sp.path}" + (f"?{sp.query}" if sp.query else ""),
                         **{c: (rec.get(c) or "") for c in CONTRACT_COLS}})
            if limit and len(rows) >= limit:
                break
    return rows, skipped


async def scrape_row(job: dict, fetcher: HttpFetcher, ledger, cfg, stats: dict,
                     lock: asyncio.Lock, pw_pool=None) -> str:
    """Fetch one article page, extract it, write the row, update *stats*; returns the state.

    Shared by both callers: the queued pass over a contract file (`enrich`) and the streaming
    pass that scrapes while the feeds are still being crawled ([pipeline.py](pipeline.py)).
    """
    status, html, err = await fetcher.get(job["article_url"])
    async with lock:
        stats["requests"] += 1
    rec = {"http_status": status, "error": err, "fetch_method": "curl"}
    content = extract_content(html, job["article_url"]) if html else None
    if content and content["body_chars"] >= cfg.min_body:
        state = "ok"
    elif cfg.pw_slots and (status != 200 or content is None or content["body_chars"] < cfg.min_body):
        if cfg.pw_max and stats["pw_used"] >= cfg.pw_max:
            async with lock:
                stats["pw_deferred"] += 1
            state = "thin" if status == 200 else "failed"
        elif status == 404 or UNRESOLVED.search(err or ""):
            async with lock:
                stats["pw_skipped"] += 1
            state = "blocked"
        else:
            async with lock:
                stats["pw_used"] += 1
            pw_status, pw_html, pw_err = await asyncio.get_running_loop().run_in_executor(
                pw_pool, functools.partial(pw_fetch, job["article_url"],
                                           cfg.pw_timeout * 1000, cfg.pw_settle))
            rec.update(http_status=pw_status, error=pw_err, fetch_method="playwright")
            if pw_html:
                pw_content = extract_content(pw_html, job["article_url"])
                if content is None or pw_content["body_chars"] > content["body_chars"]:
                    content = pw_content
            if content and content["body_chars"] >= cfg.min_body:
                state = "ok"
                async with lock:
                    stats["pw_ok"] += 1
            elif status == 200 or pw_status == 200:
                state = "thin"
            else:
                state = "blocked" if pw_status in (401, 403, 405, 406, 429) else "failed"
    elif status in (401, 403, 404, 405, 406, 429):
        state = "blocked"
    elif status == 200:
        state = "thin"
    else:
        state = "failed"

    if content:
        rec.update(body_text=content["body_text"], body_chars=content["body_chars"],
                   body_paras=content["body_paras"], content_source=content["content_source"],
                   image_url=content["image_url"], canonical_url=content["canonical_url"],
                   page_title=content["title"], title_source=content["title_source"])
        # The feed/sitemap title is the better headline when it is a real one, so the page value
        # only lands in `title` when the metadata is missing or is a section label. `title_source`
        # says which of the two survived; `page_title` always keeps what the page itself said.
        feed_title = (job["title"] or "").strip()
        if content["title"] and len(feed_title) < MIN_TITLE_CHARS:
            rec["title"] = content["title"]
        elif feed_title:
            rec["title_source"] = "feed"
        if content["description"]:
            rec.update(description=content["description"],
                       description_source=content["description_source"])
        else:
            rec["description_source"] = "feed" if job["description"] else "none"
    else:
        rec["title_source"] = "feed" if (job["title"] or "").strip() else "none"
        rec["description_source"] = "feed" if job["description"] else "none"
    ledger.record(job["url_key"], rec, state)
    async with lock:
        stats["state"][state] += 1
        if content and content["title"]:
            stats["page_titles"] += 1
        if state == "ok":
            stats["ok"] += 1
            if content:
                stats["chars"] += content["body_chars"]
                if content["body_chars"] >= cfg.min_body:
                    stats["bodies"] += 1
                if content["description"]:
                    stats["descriptions"] += 1
        if err:
            stats["errors"][err.split(":")[0][:28]] += 1
    return state


def new_stats() -> dict:
    return {"requests": 0, "ok": 0, "bodies": 0, "chars": 0, "descriptions": 0, "page_titles": 0,
            "pw_used": 0, "pw_ok": 0, "pw_skipped": 0, "pw_deferred": 0,
            "backoffs": 0, "abandoned": 0, "errors": defaultdict(int), "state": defaultdict(int)}


async def enrich(cfg) -> dict:
    rows, skipped = load_contract(Path(cfg.csv), cfg.max_age_days, cfg.limit)
    ledger = Ledger(cfg.db)
    ledger.seed(rows)
    state_of = dict(ledger.conn.execute("SELECT url_key, enrich_state FROM pages"))
    wanted = {"new", "failed", "thin", "blocked", "ok"} if cfg.redo else \
        {s.strip() for s in cfg.retry_states.split(",") if s.strip()}
    todo = [r for r in rows if state_of.get(r["url_key"], "new") in wanted]
    done_already = len(rows) - len(todo)
    print(f"seeded {len(rows):,} rows from {cfg.csv} | retry states {sorted(wanted)} "
          f"| already handled {done_already:,} | to fetch {len(todo):,} | skipped {skipped}")
    if not todo:
        return {"rows": len(rows), "fetched": 0}

    by_host: dict[str, list[dict]] = defaultdict(list)
    for r in todo:
        by_host[urlparse(r["article_url"]).netloc.lower()].append(r)
    hosts = sorted(by_host, key=lambda h: -len(by_host[h]))
    if cfg.shuffle_hosts:
        random.shuffle(hosts)
    if cfg.max_hosts:
        hosts = hosts[:cfg.max_hosts]

    # One sequential worker per host left chicagotribune.com (5,155 rows) as a single queue that
    # never finished, so shard each host's queue and let the shards share one paced fetcher.
    shard = max(1, cfg.host_shard)
    fetchers = {h: HttpFetcher(cfg.host_interval, cfg.timeout) for h in hosts}
    chunks = {h: [by_host[h][i:i + shard] for i in range(0, len(by_host[h]), shard)] for h in hosts}
    plans: list[tuple[str, list[dict], HttpFetcher]] = []
    for depth in range(max((len(c) for c in chunks.values()), default=1)):
        for h in hosts:                       # shard 0 of every host before shard 1 of any
            if depth < len(chunks[h]):
                plans.append((h, chunks[h][depth], fetchers[h]))

    stats = new_stats()
    stop_at = time.monotonic() + cfg.wall_clock if cfg.wall_clock else None
    started = time.monotonic()
    lock = asyncio.Lock()
    # Blocking browsers get their OWN executor: sharing the default one starved curl_cffi
    # (measured: HTTP timeouts 47 -> 150 on the same 600-row sample).
    pw_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.pw_slots)) \
        if cfg.pw_slots else None

    async def worker(host: str, jobs: list[dict], fetcher: HttpFetcher):
        breaker = 0
        trips = 0
        for idx, job in enumerate(jobs):
            if stop_at and time.monotonic() > stop_at:
                break
            state = await scrape_row(job, fetcher, ledger, cfg, stats, lock, pw_pool)
            if state in ("failed", "blocked"):
                breaker += 1
            else:
                breaker = 0
            if breaker >= cfg.max_host_fail:
                # Rest the host and carry on: pass A abandoned the whole queue on the first
                # trip and left 27,439 fetched-looking rows as 'new'.
                trips += 1
                breaker = 0
                if trips > cfg.host_trips:
                    reason = f"host-quarantined-after-{trips - 1}-backoffs"
                    for rest in jobs[idx + 1:]:
                        ledger.record(rest["url_key"], {"error": reason, "fetch_method": "none"}, "blocked")
                        stats["state"]["blocked"] += 1
                        stats["abandoned"] += 1
                    break
                stats["backoffs"] += 1
                await asyncio.sleep(cfg.host_cooldown)
            if ledger.pending_writes >= ledger.commit_every:
                ledger.checkpoint()

    async def heartbeat():
        while True:
            await asyncio.sleep(cfg.heartbeat)
            el = time.monotonic() - started
            done = sum(stats["state"].values())
            rate = done / el if el > 0 else 0
            eta = (len(todo) - done) / rate / 60 if rate > 0 else 0
            print(f"[{el/60:5.1f} min] done {done:,}/{len(todo):,} ({100*done/max(1,len(todo)):.1f}%) "
                  f"rate {rate:.1f}/s eta {eta:.0f} min | ok {stats['ok']:,} bodies "
                  f"{stats['bodies']:,} | descriptions {stats['descriptions']:,} "
                  f"titles {stats['page_titles']:,} | "
                  f"pw {stats['pw_used']:,} used/{stats['pw_ok']:,} won "
                  f"({stats['pw_skipped']:,} skipped) | backoffs {stats['backoffs']:,} "
                  f"abandoned {stats['abandoned']:,} | req {stats['requests']:,}")

    hb = asyncio.create_task(heartbeat())
    sem = asyncio.Semaphore(cfg.concurrency)

    async def guarded(host, jobs, fetcher):
        async with sem:
            await worker(host, jobs, fetcher)

    try:
        await asyncio.gather(*(guarded(h, j, f) for h, j, f in plans))
    finally:
        hb.cancel()
        for f in fetchers.values():      # one session per host, shared by all its shards
            await f.reset_session()
    pw_close()
    if pw_pool is not None:
        pw_pool.shutdown(wait=True)

    el = time.monotonic() - started
    done = sum(stats["state"].values())
    summary = {
        "seeded": len(rows), "attempted": done, "hosts": len(hosts), "shards": len(plans),
        "seconds": round(el, 1), "rate_per_s": round(done / el, 2) if el else 0,
        "ok": stats["ok"], "bodies_ge_min": stats["bodies"],
        "descriptions_recovered": stats["descriptions"],
        "page_titles_recovered": stats["page_titles"],
        "mean_body_chars": round(stats["chars"] / max(1, stats["bodies"])),
        "requests": stats["requests"], "playwright_used": stats["pw_used"],
        "host_backoffs": stats["backoffs"], "rows_abandoned_by_quarantine": stats["abandoned"],
        "playwright_won": stats["pw_ok"], "playwright_skipped_dead_host": stats["pw_skipped"],
        "playwright_deferred_by_budget": stats["pw_deferred"], "ledger_states": ledger.counts(),
        "states": dict(stats["state"]), "top_errors": dict(sorted(stats["errors"].items(),
                                                                  key=lambda kv: -kv[1])[:10]),
        "ledger_db": cfg.db, "skipped_at_load": skipped,
    }
    print("\n" + json.dumps(summary, indent=1, default=str))
    print("\nper-publisher yield (rows, ok-with-body>=min, with-description, mean body chars):")
    for src, n, bodies, descs, avg in ledger.yield_by_source(cfg.report_rows, cfg.report_min):
        print(f"  {src:<28} {int(n):>6,}  bodies {int(bodies or 0):>6,}  desc {int(descs or 0):>6,}  "
              f"avg {int(avg or 0):>6,}")
    if cfg.out:
        res = ledger.export(cfg.out)
        Path(cfg.out).with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str),
                                                      encoding="utf-8")
        for kind in ("accepted", "rejected"):
            p = Path(res[f"{kind}_path"])
            lines = readable.lines_in(p)
            print(f"exported {res[kind].rows:,} {kind} rows -> {p} "
                  f"({p.stat().st_size / 1e6:.1f} MB, {lines:,} lines, "
                  f"one-record-per-line={lines == res[kind].rows + 1})")
    ledger.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fetch article pages for the nine-column contract.")
    ap.add_argument("--csv", default=config.default("2_preprocessing/exports/articles_cli_100k_gold.csv"),
                    help="the nine-column contract CSV")
    ap.add_argument("--db", default=config.default("1_scraping/ledgers/enrich_30d.db"),
                    help="resume ledger (SQLite, safe to interrupt)")
    ap.add_argument("--out", default=config.default("1_scraping/exports/scraped.csv"),
                    help="export path ('' to skip)")
    ap.add_argument("--max-age-days", type=float, default=30, help="0 disables the recency filter")
    ap.add_argument("--limit", type=int, default=0, help="stop after N rows (smoke tests)")
    ap.add_argument("--concurrency", type=int, default=40, help="shard workers in flight")
    ap.add_argument("--max-hosts", type=int, default=0, help="cap the number of publishers touched")
    ap.add_argument("--host-interval", type=float, default=0.35, help="minimum seconds between hits on one host")
    ap.add_argument("--host-shard", type=int, default=250,
                    help="rows per worker; a big publisher is split across workers that share its pacer")
    ap.add_argument("--timeout", type=float, default=12.0, help="per-request timeout, seconds")
    ap.add_argument("--min-body", type=int, default=400, help="chars that count as a real body")
    ap.add_argument("--max-host-fail", type=int, default=6, help="consecutive failures before a backoff")
    ap.add_argument("--host-cooldown", type=float, default=30.0, help="seconds to rest a host after a backoff")
    ap.add_argument("--host-trips", type=int, default=3,
                    help="backoffs tolerated before the host is quarantined and its shard marked blocked")
    ap.add_argument("--pw-slots", type=int, default=3, help="0 disables the headless-Chromium retry tier")
    ap.add_argument("--pw-timeout", type=float, default=25.0)
    ap.add_argument("--pw-settle", type=int, default=1500, help="ms to wait after domcontentloaded")
    ap.add_argument("--pw-max", type=int, default=0,
                     help="Browser attempts allowed this run (0 = unlimited). A capped pass leaves "
                          "the rest as thin/failed so a later --retry-states pass can take them")
    ap.add_argument("--retry-states", default="new,failed,thin",
                     help="Comma list of enrich_state values to attempt (default: new,failed,thin)")
    ap.add_argument("--wall-clock", type=float, default=0, help="stop after N seconds (0 = no limit)")
    ap.add_argument("--heartbeat", type=float, default=30.0)
    ap.add_argument("--report-rows", type=int, default=20)
    ap.add_argument("--report-min", type=int, default=4, help="hide publishers with fewer rows than this")
    ap.add_argument("--shuffle-hosts", action="store_true", help="spread load instead of big-hosts-first")
    ap.add_argument("--redo", action="store_true", help="refetch rows already marked ok/blocked")
    return ap


def main(argv=None) -> int:
    cfg = build_parser().parse_args(argv)
    if not Path(cfg.csv).exists():
        raise SystemExit(f"no such contract file: {cfg.csv}")
    if sys.platform == "win32":
        # Playwright starts its driver with asyncio.create_subprocess_exec, which the
        # SelectorEventLoop installed by cli.main()/harvest.main() does not implement.
        # curl_cffi was verified working under Proactor, so this stage runs on Proactor.
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(enrich(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
