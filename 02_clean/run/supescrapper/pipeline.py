"""One command that crawls publisher feeds *and* scrapes the article pages concurrently.

The volume pipeline used to need three steps: ``--harvest`` lists feed/news-sitemap metadata,
``1_scraping/preprocess_articles.ipynb`` turns that CSV into the nine-column contract, and ``--enrich``
fetches each contract page. Each step had to finish before the next one started, so the page
scrapers only ever saw URLs discovered minutes earlier, and the CSV in between was pure
bookkeeping.

This module removes the handoff. Discovery and scraping run as two coroutine groups inside one
event loop:

```
discovery (harvest.harvest, N publishers in flight)
    └─> sink(source, item, method)  for every newly accepted record
           ├─> age filter + already-known check          (rows already scraped are never redone)
           └─> Ledger.seed()  -> durable 'new' row       (crash-safe: the backlog survives)
feeder (concurrent with discovery, then drains the backlog)
    └─> SELECT ... row_number() OVER (PARTITION BY source) ORDER BY pos, source
           └─> fair[source]                              (publishers interleaved)
pump
    └─> one row per publisher per pass -> queue
scrapers (M workers, one paced HttpFetcher per host)
    └─> queue.get() -> enrich.scrape_row() -> pages.enrich_state
```

The ledger is the *only* handoff: the sink seeds and nothing else stages. Handing rows straight from
the sink to the queue was measurably worse, because a sitemap child floods one publisher at a time -
the buffer filled with 4,000 rows from 3 publishers, `--queue-per-host` then caps the live queue at
24 rows for 60 workers, and the run did 5.0 rows/s with `q 19` instead of ~9.

The pump is what makes the queue *mixed*: a plain FIFO over discovery order gives every worker the
head publisher's rows, and one host paced at `--host-interval` then caps the whole run (measured:
60 workers on a queue that started with `zdnet.com`'s 2,665 rows ran 2.1 rows/s while the page CPU
budget allowed ~7).

Two properties fall out of that shape:

* **Nothing is lost when the buffer is full.** A record is written to the ledger as `new` *before*
  it is staged for the queue, so if the scrapers are behind, discovery keeps crawling and the
  leftover rows are offered by the feeder on its next pass - or by the next run, which resumes from
  the same ledger.
* **The target counts bodies, not rows.** `--target` is the number of rows that end up with
  `body_chars >= --min-body`, because a record with only a title is what the metadata-only
  harvest already produced.

`supescrapper --pipeline --sources-file 1_scraping/sources/sources_live.txt --target 100000 \
--pipeline-out 1_scraping/exports/scraped.csv`

Resume is the same command: the discovery index (`articles`, `done`) and the scrape ledger
(`pages`) live in two SQLite files - `--db` and `--index-db`.

They are deliberately separate. Both halves take `BEGIN IMMEDIATE`, the harvest index for up to
400 buffered records at a time and the ledger once per scraped page, and SQLite allows a single
writer per file. With one file, measured on the first threaded test run: `crawl sample.io ERROR
OperationalError:database is locked` (a publisher lost mid-discovery, 4 of 6 records never seen)
and three `scraper ERROR` stalls of 11-12 s each - the busy timeout expiring against a
transaction that will not commit until its buffer fills.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import random
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from . import config
from . import harvest as hs
from . import readable
from .enrich import (HttpFetcher, Ledger, age_days, new_stats, pw_close, scrape_row)


def ledger_key(url: str) -> str:
    """The `pages` primary key: host + path + query, exactly as enrich.py computes it."""
    sp = urlparse(url)
    return f"{sp.netloc.lower()}{sp.path}" + (f"?{sp.query}" if sp.query else "")


def contract_row(source: str, item: dict) -> dict:
    """A feed/sitemap record as a nine-column contract row, without the notebook."""
    url = (item.get("url") or "").strip()
    return {"url_key": ledger_key(url),
            "article_id": hs.url_key(url),
            "article_url": url,
            "source": source,
            "source_url": f"https://{source}/",
            "title": (item.get("title") or "")[:400],
            "description": (item.get("desc") or "")[:600],
            "author": (item.get("author") or "")[:120],
            "time_published": (item.get("date") or "")[:40],
            "time_scraped": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


async def run(cfg) -> dict:                                   # noqa: C901 - one orchestration flow
    if not cfg.sources:
        raise SystemExit("--pipeline needs sources: --sources-file PATH or --sources HOST ...")
    for entry in cfg.sources:
        if not Path(entry).exists() and "://" not in entry and "." not in entry:
            raise SystemExit(f"source list not found: {entry}")

    # Two writers, two files: harvest.Store owns `articles`/`done`, enrich.Ledger owns `pages`.
    index_db = getattr(cfg, "index_db", "") or str(Path(cfg.db).with_suffix("")) + "_index.db"
    store = hs.Store(index_db, cfg.per_domain)
    if cfg.redo:
        store.conn.execute("DELETE FROM done")
    ledger = Ledger(cfg.db)

    wanted = {s.strip() for s in cfg.retry_states.split(",") if s.strip()}
    known = {k for k, v in ledger.conn.execute("SELECT url_key, enrich_state FROM pages")}
    stats = new_stats()
    stats.update(discovered=0, attempted=0, skipped_age=0, skipped_seen=0, backlog=0,
                 queue_full=0, quarantined_hosts=0, worker_errors=0)
    # `--target` is cumulative across resume runs, so bodies found earlier already count.
    stats["ok"] = ledger.conn.execute(
        "SELECT COUNT(*) FROM pages WHERE enrich_state='ok'").fetchone()[0]
    # Rows still owed to this run's --retry-states. Printed at start because `--target` is
    # cumulative: a resumed ledger that already met it stops in seconds and looks like a crash.
    residual = 0
    if wanted:
        residual = ledger.conn.execute(
            f"SELECT COUNT(*) FROM pages WHERE enrich_state IN "
            f"({','.join('?' * len(wanted))})", sorted(wanted)).fetchone()[0]
    started = time.monotonic()
    overall_end = started + cfg.wall_clock if cfg.wall_clock else None
    stop = asyncio.Event()
    lock = asyncio.Lock()
    # The queue is deep and the pump rotates, so what matters is the *cap*: with a shallow queue a
    # 40-row share means the 120 rows workers can see come from 3 publishers, and libcurl holds
    # ~10 connections per host, so most workers idle. A small cap over a deep queue spans hundreds.
    queue: asyncio.Queue = asyncio.Queue(maxsize=max(cfg.scrape_concurrency, cfg.queue_max))
    fair: dict[str, deque] = {}
    queued: dict[str, int] = {}
    staged: set[str] = set()
    handoff = {"pending": 0}
    busy = {"scraping": 0}
    phase = {"discovering": True}
    seeded = asyncio.Event()
    fetchers: dict[str, HttpFetcher] = {}
    host_fails: dict[str, int] = {}
    host_trips: dict[str, int] = {}
    host_rest: dict[str, float] = {}
    quarantine: set[str] = set()
    attempted: set[str] = set()

    pw_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.pw_slots)) \
        if cfg.pw_slots else None

    # ── discovery side: crawl feeds/sitemaps, hand every new record to the scrapers ──
    buffer_: list[dict] = []

    def offer(row: dict) -> bool:
        """Stage an already-seeded row for the pump; False while the handoff buffer is full."""
        if handoff["pending"] >= cfg.queue_max:
            return False
        staged.add(row["url_key"])
        fair.setdefault(row["source"], deque()).append(row)
        handoff["pending"] += 1
        return True

    async def pump():
        """Move staged rows into the live queue one publisher per pass."""
        while not stop.is_set():
            moved = 0
            for src in list(fair):
                dq = fair[src]
                if not dq:
                    fair.pop(src, None)
                    continue
                if queued.get(src, 0) >= cfg.queue_per_host or queue.full():
                    continue                        # this publisher has its share, or nobody is free
                queue.put_nowait(dq.popleft())
                handoff["pending"] -= 1
                queued[src] = queued.get(src, 0) + 1
                moved += 1
            if not moved:
                await asyncio.sleep(0.005)

    async def flush_buffer():
        """Seed a batch: a scraper must never see a row the ledger lacks, so the ledger goes first."""
        if not buffer_:
            return
        batch, buffer_[:] = list(buffer_), []
        ledger.seed(batch)
        seeded.set()                            # the feeder is otherwise polling an empty backlog

    async def sink(source: str, item: dict, method: str):
        if stop.is_set():
            return
        row = contract_row(source, item)
        if not row["article_url"].startswith("http") or not row["title"]:
            return
        if cfg.max_age_days:
            age = age_days(row["time_published"], row["time_scraped"])
            if age is not None and age > cfg.max_age_days:
                stats["skipped_age"] += 1
                return
        if row["url_key"] in known:
            stats["skipped_seen"] += 1
            return
        known.add(row["url_key"])
        stats["discovered"] += 1
        buffer_.append(row)
        if len(buffer_) >= cfg.seed_batch:
            await flush_buffer()

    hstats = {"added": 0, "offsite": 0, "indexes": 0, "sitemaps": 0, "feeds": 0, "by_method": {}}
    hcfg = SimpleNamespace(domain_deadline=cfg.discovery_domain_deadline, timeout=cfg.discovery_timeout,
                           children=cfg.discovery_children, slug_titles=cfg.slug_titles,
                           per_domain=cfg.per_domain, target=max(cfg.target * 4, store.total + 1))
    domains = hs.load_domains(cfg.sources)
    todo = [d for d in domains if d not in store.finished()]
    random.Random(cfg.seed).shuffle(todo)
    disc_sem = asyncio.Semaphore(cfg.discovery_inflight)
    disc_pacer = hs.Pacer(cfg.discovery_host_interval)
    disc_state = {"hosts_done": 0, "hosts_total": len(todo)}
    print(f"[{time.strftime('%H:%M:%S')}] start publishers={len(domains)} to_crawl={len(todo)} "
          f"resume_index={store.total} resume_ledger={len(known)} target={cfg.target} "
          f"residual={residual} retry_states={sorted(wanted)} "
          f"budget={'unbounded' if not overall_end else f'{cfg.wall_clock/60:.1f}min'}", flush=True)
    if stats["ok"] >= cfg.target and residual:
        print(f"  NOTE the ledger already holds {stats['ok']:,} bodies, past --target "
              f"{cfg.target:,}, so the watchdog stops at once and {residual:,} residual rows are "
              f"left alone. Raise --target above {stats['ok']:,} to re-scrape them.", flush=True)

    async def crawl(domain: str):
        if stop.is_set():
            return
        try:
            name, added, reason, reqs = await hs.harvest(domain, store, disc_sem, disc_pacer,
                                                          hcfg, hstats, sink=sink)
            store.mark_done(name, added, reason)
            async with lock:
                disc_state["hosts_done"] += 1
            print(f"[{time.strftime('%H:%M:%S')}] crawl {name:27s} +{added:5d} {reason:9s} req={reqs:3d} "
                  f"queued={stats['discovered']}", flush=True)
        except Exception as exc:
            print(f"[{time.strftime('%H:%M:%S')}] crawl {domain:27s} ERROR "
                  f"{type(exc).__name__}:{str(exc)[:60]}", flush=True)

    async def discover():
        for i in range(0, len(todo), cfg.discovery_hosts):
            if stop.is_set():
                break
            await asyncio.gather(*(crawl(d) for d in todo[i:i + cfg.discovery_hosts]))
            store.flush()
        await flush_buffer()

    # ── scraper side: M workers, one paced session per host ────────────────────
    async def rest(host: str):
        due = host_rest.get(host, 0.0)
        wait = due - time.monotonic()
        if wait > 0:
            await asyncio.sleep(min(wait, cfg.host_cooldown))

    async def penalty(host: str):
        """A host that keeps failing rests for `host_cooldown`; after `host_trips` it is dropped."""
        async with lock:
            host_fails[host] = 0
            trips = host_trips[host] = host_trips.get(host, 0) + 1
            if trips > cfg.host_trips:
                quarantine.add(host)
                stats["quarantined_hosts"] = len(quarantine)
                return True
            host_rest[host] = time.monotonic() + cfg.host_cooldown
            stats["backoffs"] += 1
        await rest(host)
        return False

    async def scraper():
        while not stop.is_set():
            try:
                # A short poll: with 0.5 s the workers slept through the first handoff, so the
                # rows sat in a ready queue while discovery finished.
                row = await asyncio.wait_for(queue.get(), 0.05)
            except asyncio.TimeoutError:
                continue
            try:
                busy["scraping"] += 1
                url = row["article_url"]
                host = urlparse(url).netloc.lower()
                async with lock:
                    src = row["source"]
                    if queued.get(src, 0):
                        queued[src] -= 1            # free this publisher's share for the pump
                    staged.discard(row["url_key"])
                    attempted.add(row["url_key"])
                    stats["attempted"] += 1
                if host in quarantine:
                    ledger.record(row["url_key"], {"error": "host-quarantined",
                                                  "fetch_method": "none"}, "blocked")
                    async with lock:
                        stats["state"]["blocked"] += 1
                        stats["abandoned"] += 1
                    continue
                await rest(host)
                fetcher = fetchers.get(host)
                if fetcher is None:
                    fetcher = fetchers[host] = HttpFetcher(cfg.host_interval, cfg.timeout)
                state = await scrape_row(row, fetcher, ledger, cfg, stats, lock, pw_pool)
                async with lock:
                    dead = state in ("failed", "blocked")
                    host_fails[host] = host_fails.get(host, 0) + 1 if dead else 0
                    over = host_fails[host] >= cfg.max_host_fail
                if over:
                    await penalty(host)
                if ledger.pending_writes >= ledger.commit_every:
                    ledger.checkpoint()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # A silent worker death would strand its whole share of the target, so make noise.
                async with lock:
                    stats["worker_errors"] += 1
                print(f"[{time.strftime('%H:%M:%S')}] scraper ERROR {type(exc).__name__}:"
                      f"{str(exc)[:140]}", flush=True)
            finally:
                busy["scraping"] -= 1
                queue.task_done()

    async def watchdog():
        while not stop.is_set():
            await asyncio.sleep(1)
            if stats["ok"] >= cfg.target:
                stop.set()
            elif overall_end and time.monotonic() > overall_end:
                stop.set()

    async def heartbeat():
        while True:
            await asyncio.sleep(cfg.heartbeat)
            el = time.monotonic() - started
            rate = stats["attempted"] / el if el > 0 else 0
            ok_share = stats["ok"] / max(1, stats["attempted"])
            need = max(0, cfg.target - stats["ok"])
            eta = need / max(rate * max(ok_share, 0.01), 0.01) / 60
            print(f"[{el/60:5.1f} min] ok {stats['ok']:,}/{cfg.target:,} "
                  f"({100*stats['ok']/max(1, cfg.target):.1f}%) | scraped {stats['attempted']:,} "
                  f"rate {rate:.1f}/s eta {eta:.0f} min | desc {stats['descriptions']:,} "
                  f"titles {stats['page_titles']:,} "
                  f"mean {stats['chars']//max(1, stats['bodies']):,}ch | "
                  f"disc {stats['discovered']:,} hosts {disc_state['hosts_done']}/"
                  f"{disc_state['hosts_total']} | q {queue.qsize()} fair {handoff['pending']:,}"
                  f"/{len(fair)}p fed {stats['backlog']:,} full {stats['queue_full']:,} | "
                  f"backoffs {stats['backoffs']:,} quarantined {len(quarantine)} "
                  f"abandoned {stats['abandoned']:,} | req {stats['requests']:,}", flush=True)
            if stop.is_set():
                return

    async def drain():
        # A row a worker has taken is not finished: the shallow queue empties while scrapes are
        # still in flight, and cancelling then would leave those rows marked `new` forever.
        while (handoff["pending"] or not queue.empty() or busy["scraping"]) and not stop.is_set():
            await asyncio.sleep(0.2)

    def backlog_cursor():
        """A streaming read over the rows still worth scraping, publishers interleaved.

        `row_number() OVER (PARTITION BY source)` + ORDER BY pos publishes the backlog in
        round-robin, so one publisher's 12,000 leftover rows cannot own the queue again. The sort
        costs ~0.7 s of CPU on a 38k-row backlog, so the feeder opens one cursor and streams it for
        the whole run rather than re-querying per batch.
        """
        placeholders = ",".join("?" * len(wanted))
        return ledger.conn.execute(
            "SELECT url_key,article_id,article_url,source,source_url,title,description,author,"
            "time_published,time_scraped FROM ("
            "  SELECT *, row_number() OVER (PARTITION BY source ORDER BY rowid) AS pos FROM pages"
            f"  WHERE enrich_state IN ({placeholders})) "
            "ORDER BY pos, source", tuple(sorted(wanted)))

    async def offer_rows(cur) -> tuple[int, int]:
        """Stage everything the cursor yields, waiting on the buffer as needed. (offered, scanned)."""
        offered = scanned = 0
        while not stop.is_set():
            chunk = cur.fetchmany(500)
            if not chunk:
                break
            for r in chunk:
                if stop.is_set():
                    return offered, scanned
                scanned += 1
                row = dict(zip(("url_key", "article_id", "article_url", "source", "source_url",
                                 "title", "description", "author", "time_published", "time_scraped"), r))
                if row["url_key"] in attempted or row["url_key"] in staged:
                    continue
                offered += 1
                stats["backlog"] += 1
                waited = False
                while not offer(row):
                    if stop.is_set():
                        return offered, scanned
                    if not waited:      # scrapers are behind: the handoff buffer is saturated
                        waited = True
                        stats["queue_full"] += 1
                    await asyncio.sleep(cfg.queue_poll)
        return offered, scanned

    async def feeder():
        """Keep the handoff topped up from the ledger, the whole time discovery runs.

        The sink cannot be the handoff: it floods one publisher at a time (a single sitemap child
        holds 40k records), so a sink-fed buffer can hold 4,000 rows from 3 publishers - and with
        `--queue-per-host 8` that is 24 rows for 60 workers, i.e. most of them idle. Seeding the
        ledger and offering from it in round-robin keeps the queue mixed even while discovery is
        the busy half. Measured on the wave-2 launch: sink-fed 5.0 rows/s with `q 19`, ledger-fed
        the same workers hold ~9 rows/s with `q 100+`.
        """
        idle = 0
        while not stop.is_set():
            await flush_buffer()
            offered, scanned = await offer_rows(backlog_cursor())
            if offered:
                idle = 0
                continue
            if not phase["discovering"]:
                return
            if scanned:               # rows exist but are all in flight; give the ledger a moment
                idle += 1
                await asyncio.sleep(min(0.5 * idle, 5.0))
                continue
            idle += 1
            seeded.clear()
            try:                        # nothing to offer: wake when discovery seeds a batch
                await asyncio.wait_for(seeded.wait(), timeout=min(0.5 * idle, 5.0))
            except asyncio.TimeoutError:
                pass

    hb = asyncio.create_task(heartbeat())
    wd = asyncio.create_task(watchdog())
    shm = asyncio.create_task(pump())
    scrapers = [asyncio.create_task(scraper()) for _ in range(cfg.scrape_concurrency)]
    try:
        shf = asyncio.create_task(feeder())
        await discover()
        phase["discovering"] = False
        await shf                                   # last pass over the backlog, then it returns
        shf = None
        await drain()
    finally:
        stop.set()
        tasks = [*scrapers, hb, wd, shm, *([shf] if shf else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await flush_buffer()
        for fetcher in fetchers.values():
            await fetcher.reset_session()
        pw_close()
        if pw_pool is not None:
            pw_pool.shutdown(wait=True)

    el = time.monotonic() - started
    summary = {
        "seconds": round(el, 1), "target": cfg.target, "ok_bodies": stats["ok"],
        "attempted": stats["attempted"],
        "attempted_per_s": round(stats["attempted"] / el, 2) if el else 0,
        "bodies_per_s": round(stats["state"].get("ok", 0) / el, 2) if el else 0,
        "descriptions_recovered": stats["descriptions"],
        "page_titles_recovered": stats["page_titles"],
        "mean_body_chars": round(stats["chars"] / max(1, stats["bodies"])),
        "discovered": stats["discovered"], "rows_fed_from_ledger": stats["backlog"],
        "handoff_full_waits": stats["queue_full"], "skipped_seen": stats["skipped_seen"],
        "skipped_age": stats["skipped_age"], "publishers_crawled": disc_state["hosts_done"],
        "requests": stats["requests"], "playwright_used": stats["pw_used"],
        "playwright_won": stats["pw_ok"], "host_backoffs": stats["backoffs"],
        "hosts_quarantined": len(quarantine), "rows_abandoned_by_quarantine": stats["abandoned"],
        "worker_errors": stats["worker_errors"],
        "states": dict(stats["state"]),
        "top_errors": dict(sorted(stats["errors"].items(), key=lambda kv: -kv[1])[:10]),
        "harvest_stats": {k: v for k, v in hstats.items() if k != "by_method"},
        "methods": hstats["by_method"], "ledger_db": cfg.db, "index_db": index_db,
        "ledger_states": ledger.counts(),
    }
    print("\n" + json.dumps(summary, indent=1, default=str), flush=True)
    print("\nper-publisher yield (rows, ok-with-body>=min, with-description, mean body chars):",
          flush=True)
    for src, n, bodies, descs, avg in ledger.yield_by_source(cfg.report_rows, cfg.report_min):
        print(f"  {src:<28} {int(n):>6,}  bodies {int(bodies or 0):>6,}  desc {int(descs or 0):>6,}  "
              f"avg {int(avg or 0):>6,}", flush=True)
    if cfg.out:
        states = [s.strip() for s in cfg.out_states.split(",") if s.strip()]
        states = [s for s in states if s.isalpha()]
        where = "" if not states or states == ["all"] else \
            "enrich_state IN (" + ",".join(f"'{s}'" for s in states) + ")"
        res = ledger.export(cfg.out, where=where)
        Path(cfg.out).with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str),
                                                      encoding="utf-8")
        printed = where or "no filter"
        for kind in ("accepted", "rejected"):
            p = Path(res[f"{kind}_path"])
            lines = readable.lines_in(p)
            print(f"exported {res[kind].rows:,} {kind} rows -> {p} "
                  f"({p.stat().st_size / 1e6:.1f} MB, {lines:,} lines, "
                  f"one-record-per-line={lines == res[kind].rows + 1}) [{printed}]", flush=True)
        print(f"the rejected file is this step's re-scrape pool: every row keeps its "
              f"http_status, error and attempts", flush=True)
    print(f"index rows in {index_db}: articles={store.total} "
          f"hosts_done={len(store.finished())}", flush=True)
    ledger.close()
    store.conn.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Crawl publisher feeds and scrape the article pages concurrently.")
    ap.add_argument("--sources", nargs="+", default=[config.default("1_scraping/sources/sources_live.txt")],
                    help="publisher-host files and/or bare hosts")
    ap.add_argument("--target", type=int, default=100000,
                    help="rows that must end with a real body (default: 100000)")
    ap.add_argument("--db", default=config.default("1_scraping/ledgers/news_live.db"),
                    help=f"scrape ledger + resume state (default: {config.default('1_scraping/ledgers/news_live.db')})")
    ap.add_argument("--index-db", default="",
                    help="discovery index; separate file so it never blocks the ledger writes "
                         "(default: <db without extension>_index.db)")
    ap.add_argument("--out", default=config.default("1_scraping/exports/scraped.csv"),
                    help="export path ('' to skip)")
    ap.add_argument("--out-states", default="ok,thin,blocked,failed",
                    help="enrich_state rows to export; the unfetched backlog stays in the ledger "
                         "('all' exports every row)")
    ap.add_argument("--max-age-days", type=float, default=0,
                    help="only scrape articles published within N days (0 = no limit)")
    # discovery
    ap.add_argument("--discovery-hosts", type=int, default=120,
                    help="publishers crawled in each batch (default: 120)")
    ap.add_argument("--discovery-inflight", type=int, default=200, help="global feed requests (default: 200)")
    ap.add_argument("--discovery-host-interval", type=float, default=0.05,
                    help="minimum seconds between feed hits on one host (default: 0.05)")
    ap.add_argument("--discovery-domain-deadline", type=float, default=150.0,
                    help="seconds a single publisher may take over its feed/sitemap list")
    ap.add_argument("--discovery-timeout", type=float, default=9.0)
    ap.add_argument("--discovery-children", type=int, default=60, help="sitemap children per index")
    ap.add_argument("--per-domain", type=int, default=12000, help="record cap per publisher")
    ap.add_argument("--slug-titles", action="store_true", help="accept URL-slug titles (fill pass)")
    # scraping
    ap.add_argument("--scrape-concurrency", type=int, default=90, help="page workers (default: 90)")
    ap.add_argument("--host-interval", type=float, default=0.25,
                    help="minimum seconds between page hits on one host (default: 0.25)")
    ap.add_argument("--timeout", type=float, default=12.0, help="per-page timeout")
    ap.add_argument("--min-body", type=int, default=400, help="chars that count as a real body")
    ap.add_argument("--max-host-fail", type=int, default=6, help="consecutive failures before a backoff")
    ap.add_argument("--host-cooldown", type=float, default=30.0)
    ap.add_argument("--host-trips", type=int, default=3, help="backoffs before a host is dropped")
    ap.add_argument("--pw-slots", type=int, default=0,
                    help="headless-Chromium retry tier size; 0 disables (default: 0)")
    ap.add_argument("--pw-timeout", type=float, default=25.0)
    ap.add_argument("--pw-settle", type=int, default=1500)
    ap.add_argument("--pw-max", type=int, default=0, help="browser attempts this run (0 = unlimited)")
    # orchestration
    ap.add_argument("--queue-max", type=int, default=4000,
                    help="rows staged for handoff beyond the live queue (default: 4000)")
    ap.add_argument("--queue-per-host", type=int, default=8,
                    help="max rows of one publisher allowed in the live queue (default: 8)")
    ap.add_argument("--queue-poll", type=float, default=0.1,
                    help="seconds between handoff-slot polls while the buffer is saturated")
    ap.add_argument("--seed-batch", type=int, default=200, help="rows per ledger write")
    ap.add_argument("--retry-states", default="new,failed,thin,blocked",
                    help="states to attempt when resuming or filling (default: new,failed,thin,blocked)")
    ap.add_argument("--redo", action="store_true", help="re-crawl publishers already marked done")
    ap.add_argument("--wall-clock", type=float, default=0, help="hard seconds budget (0 = none)")
    ap.add_argument("--heartbeat", type=float, default=30.0)
    ap.add_argument("--report-rows", type=int, default=20)
    ap.add_argument("--report-min", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    return ap


def main(argv=None, *, report: dict | None = None) -> int:
    """Run one pipeline. Returns the process exit status, never a row count.

    `report` is how a caller (the CLI) gets the measured summary without the exit code being
    mistaken for it: `cli._run_pipeline` used to print this function's return value as
    "0 articles with real body text" after a run that had actually written 21,000 bodies.
    """
    cfg = build_parser().parse_args(argv)
    if sys.platform == "win32":
        # Same reason enrich.main() does it: the browser tier needs the Proactor loop, and
        # curl_cffi + SQLite were both verified working under it.
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    summary = asyncio.run(run(cfg))
    if report is not None:
        report.update(summary)
    # 0, not the body count: `sys.exit(main())` truncates 40,003 to 67, so a run that hit its target
    # would look like a failure to any `&&` chain. The counts are in the printed summary.
    return 0


if __name__ == "__main__":
    sys.exit(main())
