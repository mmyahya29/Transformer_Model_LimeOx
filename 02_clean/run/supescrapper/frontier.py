"""SQLite-backed persistent frontier (Phase I-A).

Replaces:
  * .news_checkpoint.json
  * in-memory _Dedup (global_dedup)
  * in-memory _path_keys set
  * in-memory articles_buffer / all_articles

Table: urls        —  URL frontier with states new|fetching|done|blocked|stale|dup|failed
Table: articles    —  extracted article records (durable, de-duped by url_canon and title_hash)
Table: path_keys   —  cross-host path dedup (bbc.com/bbc.co.uk)

Uses SQLite in WAL mode with a busy timeout.
Commits every 200 rows or 2 seconds (whichever comes first).
"""
from __future__ import annotations

import csv as _csv
import hashlib
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_STATES = ("new", "fetching", "done", "blocked", "stale", "dup", "failed")

_SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS urls (
    url_canon   TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    via         TEXT NOT NULL DEFAULT 'discovery',
    pub_date    TEXT,
    state       TEXT NOT NULL DEFAULT 'new',
    attempts    INTEGER NOT NULL DEFAULT 0,
    next_try_at REAL NOT NULL DEFAULT 0,
    http_status INTEGER,
    fetched_at  REAL,
    updated_at  REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_urls_state ON urls(state, next_try_at);
CREATE INDEX IF NOT EXISTS idx_urls_source ON urls(source, state);

CREATE TABLE IF NOT EXISTS articles (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name   TEXT NOT NULL,
    website_url   TEXT NOT NULL,
    article_url   TEXT NOT NULL,
    article_id    TEXT,
    title         TEXT NOT NULL,
    description   TEXT,
    author        TEXT,
    time_published TEXT,
    scraped_at    TEXT NOT NULL,
    source_urls   TEXT,
    method        TEXT,
    url_canon     TEXT NOT NULL UNIQUE,
    title_hash    TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_articles_source ON articles(source_name);
CREATE INDEX IF NOT EXISTS idx_articles_url_canon ON articles(url_canon);
CREATE UNIQUE INDEX IF NOT EXISTS idx_articles_title_hash ON articles(title_hash) WHERE title_hash IS NOT NULL AND title_hash != '';

CREATE TABLE IF NOT EXISTS path_keys (
    path_key    TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_title_hash(title: str, pub_date: str | None = None) -> str:
    """Compute sha1(normalized_title + date[:10]) to deduplicate syndicated wire articles."""
    norm_title = " ".join((title or "").lower().split())
    date_prefix = (pub_date or "")[:10].strip()
    return hashlib.sha1(f"{norm_title}|{date_prefix}".encode("utf-8")).hexdigest()


class Frontier:
    """Thread-safe SQLite persistent frontier for the news crawler."""

    def __init__(self, db_path: str | Path = ".news_frontier.db"):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._pending_commits = 0
        self._last_commit = time.monotonic()
        
        # Initialize database schema
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,  # autocommit mode, transactions managed explicitly
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def enqueue(self, url: str, source: str, via: str = "discovery", pub_date: str | None = None) -> bool:
        """Enqueue a discovered candidate URL into the frontier. Returns True if newly inserted."""
        from .news_crawler import _normalize_url_key
        canon = _normalize_url_key(url)
        now = time.time()
        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO urls (url_canon, source, via, pub_date, state, attempts, next_try_at, updated_at)
                    VALUES (?, ?, ?, ?, 'new', 0, ?, ?)
                    ON CONFLICT(url_canon) DO NOTHING
                    """,
                    (canon, source, via, pub_date, now, now),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    self._check_commit()
                return inserted
            except Exception:
                return False

    def enqueue_batch(self, items: list[tuple[str, str, str, str | None]]) -> int:
        """Bulk-enqueue (url, source, via, pub_date) tuples."""
        from .news_crawler import _normalize_url_key
        now = time.time()
        rows = [(_normalize_url_key(u), src, via, pdate, now, now) for u, src, via, pdate in items]
        if not rows:
            return 0
        with self._lock:
            try:
                cur = self._conn.executemany(
                    """
                    INSERT INTO urls (url_canon, source, via, pub_date, state, attempts, next_try_at, updated_at)
                    VALUES (?, ?, ?, ?, 'new', 0, ?, ?)
                    ON CONFLICT(url_canon) DO NOTHING
                    """,
                    rows,
                )
                inserted = cur.rowcount if cur.rowcount > 0 else 0
                self._check_commit(force=True)
                return inserted
            except Exception:
                return 0

    def claim_batch(self, limit: int = 96, source: str | None = None) -> list[dict[str, Any]]:
        """Claim a batch of candidate URLs for fetching by moving their state to 'fetching'."""
        now = time.time()
        with self._lock:
            try:
                if source:
                    cur = self._conn.execute(
                        """
                        SELECT url_canon, source, via, pub_date, state FROM urls
                        WHERE state = 'new' AND next_try_at <= ? AND source = ?
                        ORDER BY next_try_at ASC
                        LIMIT ?
                        """,
                        (now, source, limit),
                    )
                else:
                    cur = self._conn.execute(
                        """
                        SELECT url_canon, source, via, pub_date, state FROM urls
                        WHERE state = 'new' AND next_try_at <= ?
                        ORDER BY next_try_at ASC
                        LIMIT ?
                        """,
                        (now, limit),
                    )
                rows = cur.fetchall()
                if not rows:
                    return []
                canons = [r["url_canon"] for r in rows]
                placeholders = ",".join("?" for _ in canons)
                self._conn.execute(
                    f"""
                    UPDATE urls
                    SET state = 'fetching', attempts = attempts + 1, updated_at = ?
                    WHERE url_canon IN ({placeholders})
                    """,
                    [now] + canons,
                )
                return [dict(r) for r in rows]
            except Exception:
                return []

    def mark_done(self, url_canon: str, http_status: int | None = None) -> None:
        self._set_state(url_canon, "done", http_status)

    def mark_blocked(self, url_canon: str, http_status: int | None = None) -> None:
        self._set_state(url_canon, "blocked", http_status)

    def mark_stale(self, url_canon: str) -> None:
        self._set_state(url_canon, "stale", None)

    def mark_failed(self, url_canon: str, retry_after: float | None = None) -> None:
        now = time.time()
        with self._lock:
            try:
                if retry_after:
                    next_try = now + retry_after
                    self._conn.execute(
                        "UPDATE urls SET state='new', next_try_at=?, updated_at=? WHERE url_canon=?",
                        (next_try, now, url_canon),
                    )
                else:
                    self._conn.execute(
                        "UPDATE urls SET state='failed', updated_at=? WHERE url_canon=?",
                        (now, url_canon),
                    )
                self._check_commit()
            except Exception:
                pass

    def _set_state(self, url_canon: str, state: str, http_status: int | None) -> None:
        now = time.time()
        with self._lock:
            try:
                self._conn.execute(
                    "UPDATE urls SET state=?, http_status=?, fetched_at=?, updated_at=? WHERE url_canon=?",
                    (state, http_status, now, now, url_canon),
                )
                self._check_commit()
            except Exception:
                pass

    def record_article(self, record: dict[str, Any]) -> bool:
        """Insert a unique article record into the database. Returns True if newly recorded."""
        title = (record.get("title") or "").strip()
        pub_date = record.get("time_published") or ""
        url_canon = record.get("url_canon")
        title_hash = record.get("title_hash") or make_title_hash(title, pub_date)
        scraped_at = record.get("scraped_at") or _now_utc()
        created_at = _now_utc()

        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO articles (
                        source_name, website_url, article_url, article_id,
                        title, description, author, time_published,
                        scraped_at, source_urls, method, url_canon, title_hash, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(url_canon) DO NOTHING
                    """,
                    (
                        record.get("source_name", ""),
                        record.get("website_url", ""),
                        record.get("article_url", ""),
                        record.get("article_id", ""),
                        title,
                        record.get("description", ""),
                        record.get("author", ""),
                        pub_date,
                        scraped_at,
                        record.get("source_urls", ""),
                        record.get("method", ""),
                        url_canon,
                        title_hash,
                        created_at,
                    ),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    self._pending_commits += 1
                    self._check_commit()
                return inserted
            except sqlite3.IntegrityError:
                # Caught duplicate title_hash or url_canon
                return False
            except Exception:
                return False

    def add_path_key(self, path_key: str, source: str) -> bool:
        """Insert a path key for mirror deduplication (e.g. bbc.com vs bbc.co.uk)."""
        now = _now_utc()
        with self._lock:
            try:
                cur = self._conn.execute(
                    "INSERT INTO path_keys (path_key, source, created_at) VALUES (?, ?, ?) ON CONFLICT(path_key) DO NOTHING",
                    (path_key, source, now),
                )
                inserted = cur.rowcount > 0
                if inserted:
                    self._check_commit()
                return inserted
            except Exception:
                return False

    def path_key_exists(self, path_key: str) -> bool:
        with self._lock:
            try:
                cur = self._conn.execute("SELECT 1 FROM path_keys WHERE path_key=?", (path_key,))
                return cur.fetchone() is not None
            except Exception:
                return False

    def stats(self) -> dict[str, int]:
        """Return counts of frontier URLs by state."""
        with self._lock:
            try:
                cur = self._conn.execute("SELECT state, count(*) AS cnt FROM urls GROUP BY state")
                return {r["state"]: r["cnt"] for r in cur.fetchall()}
            except Exception:
                return {}

    def article_count(self, source_name: str | None = None) -> int:
        """Return the count of unique durable articles recorded."""
        with self._lock:
            try:
                if source_name:
                    cur = self._conn.execute("SELECT count(*) FROM articles WHERE source_name=?", (source_name,))
                else:
                    cur = self._conn.execute("SELECT count(*) FROM articles")
                row = cur.fetchone()
                return row[0] if row else 0
            except Exception:
                return 0

    def source_counts(self) -> dict[str, int]:
        """Return article counts grouped by source."""
        with self._lock:
            try:
                cur = self._conn.execute("SELECT source_name, count(*) AS cnt FROM articles GROUP BY source_name")
                return {r["source_name"]: r["cnt"] for r in cur.fetchall()}
            except Exception:
                return {}

    def export_csv(self, dest_path: str | Path, fields: list[str] | None = None) -> int:
        """Stream all articles directly from SQLite into a CSV file."""
        from .news_crawler import CSV_FIELDS
        out_fields = fields or CSV_FIELDS
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT source_name, website_url, article_url, article_id,
                       title, description, author, time_published,
                       scraped_at, source_urls, method
                FROM articles ORDER BY id ASC
                """
            )
            with dest.open("w", newline="", encoding="utf-8") as f:
                writer = _csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
                writer.writeheader()
                while True:
                    rows = cur.fetchmany(1000)
                    if not rows:
                        break
                    for r in rows:
                        writer.writerow(dict(r))
                        count += 1
        return count

    def read_all_articles(self) -> list[dict[str, Any]]:
        """Return all durable articles as dictionaries."""
        with self._lock:
            try:
                cur = self._conn.execute(
                    """
                    SELECT source_name, website_url, article_url, article_id,
                           title, description, author, time_published,
                           scraped_at, source_urls, method, url_canon, title_hash
                    FROM articles ORDER BY id ASC
                    """
                )
                return [dict(r) for r in cur.fetchall()]
            except Exception:
                return []

    def _check_commit(self, force: bool = False) -> None:
        """Commit when 200 rows are pending or 2 seconds have elapsed."""
        now = time.monotonic()
        if force or self._pending_commits >= 200 or (now - self._last_commit >= 2.0):
            try:
                self._conn.commit()
            except Exception:
                pass
            self._pending_commits = 0
            self._last_commit = now

    def flush(self) -> None:
        with self._lock:
            self._check_commit(force=True)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass
