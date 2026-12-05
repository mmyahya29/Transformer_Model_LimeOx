"""Stage 4 — topic-label the validated corpus through NVIDIA's inference endpoint.

A batch of validated rows becomes one `chat/completions` request, and every label returned is
written to a SQLite ledger in the transaction that closes that batch, so a stopped run resumes at
the unlabeled row instead of re-paying for work it already did.

    python 4_labeling/label_categories.py --dry-run --max-rows 160    # show the prompt, call nothing
    python 4_labeling/label_categories.py --max-rows 200             # prove it labels, on a slice
    python 4_labeling/label_categories.py --batch-size 32 --concurrency 20   # the corpus (measured 68 rows/s)
    python 4_labeling/label_categories.py --join-only                # rebuild the final pair from the ledger

Output is every input column plus `category` (+ `category_also`, `label_model`, `labeled`), written
as the `supescrapper.readable` pair the other steps hand off with: `labeled.accepted.csv` is the
deliverable - one physical line per article, full body, full headline, its topic labels - and
`labeled.rejected.csv` is the rows that came back unlabeled, which the same command rebuilds from the
ledger with zero API calls.

The validated file renames eight corpus columns and carries none of `article_id`, `source_url`,
`page_title`, `description_source`, `attempts`, `error`, `fetched_at`, so the join merges those back
from `--corpus` and the deliverable holds every feature the corpus has, once each.
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

from supescrapper import readable

try:  # a captured stdout (notebook kernel, pytest) is not a TextIOWrapper and refuses reconfigure
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
csv.field_size_limit(2 ** 31 - 1)

ROOT = Path(__file__).resolve().parents[1]   # this file lives in 4_labeling/, the data lives at repo root
DEFAULT_IN = ROOT / "3_validation" / "outputs" / "run" / "validated.accepted.csv"
DEFAULT_OUT = ROOT / "4_labeling" / "exports" / "labeled.csv"
DEFAULT_DB = ROOT / "4_labeling" / "ledgers" / "labels.db"
DEFAULT_LABELS = ROOT / "4_labeling" / "exports" / "labels_incremental.csv"
DEFAULT_KEY_FILE = ROOT / "NVIDIA_API.env"
DEFAULT_CORPUS = ROOT / "2_preprocessing" / "exports" / "preprocessed.accepted.csv"
BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

CATEGORIES = ["market", "technology", "health", "energy", "politics",
              "sports", "entertainment", "science", "world", "other"]
REQUIRED = ["market", "technology", "health", "energy", "politics"]

ALIASES = {
    "stocks": "market", "stock": "market", "stock market": "market", "markets": "market",
    "finance": "market", "business": "market", "economy": "market", "economic": "market",
    "earnings": "market", "banking": "market", "crypto": "market", "bitcoin": "market",
    "tech": "technology", "ai": "technology", "computers": "technology",
    "internet": "technology", "gaming": "technology", "software": "technology",
    "healthcare": "health", "medical": "health", "medicine": "health",
    "climate": "energy", "environment": "energy", "oil": "energy", "gas": "energy",
    "power": "energy", "nuclear": "energy", "renewables": "energy",
    "government": "politics", "election": "politics", "elections": "politics",
    "congress": "politics", "war": "politics", "conflict": "politics",
    "diplomacy": "politics", "foreign policy": "politics",
    "world news": "world", "international": "world", "disaster": "world",
    "football": "sports", "cricket": "sports", "basketball": "sports", "olympics": "sports",
    "film": "entertainment", "movie": "entertainment", "music": "entertainment",
    "celebrity": "entertainment", "art": "entertainment", "arts": "entertainment",
    "space": "science", "research": "science",
}

INSTRUCTIONS = (
    "You are a news-desk topic tagger. For each numbered article choose ONE primary category "
    "from this closed list:\n"
    + " | ".join(CATEGORIES) + "\n"
    "'market' = stocks, indices, earnings, commodities, central banks, corporate finance. "
    "'technology' = computing, AI, chips, software, internet platforms, consumer electronics. "
    "'health' = medicine, disease, public health, hospitals. "
    "'energy' = oil, gas, power grids, renewables, nuclear. "
    "'politics' = government, elections, legislation, diplomacy, conflict. "
    "'sports' = games, teams, athletes. 'entertainment' = film, music, celebrity, arts. "
    "'science' = research, space, discovery. 'world' = foreign affairs and disasters not "
    "covered by politics. 'other' only when nothing above fits.\n"
    "Return JSON with no prose and one object per article, in the same order:\n"
    '{"labels":[{"i":0,"c":"politics","also":["world"]}]}\n'
    "'also' lists any other category that genuinely applies; use [] when none does.\n\n"
)

PAIR_RE = re.compile(r'"i"\s*:\s*(\d+)\s*,\s*"c"\s*:\s*"([a-zA-Z &\-]+)"')


def log(msg, fh=None):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def url_key(raw):
    """Same normalisation merge_live uses, so a label survives a re-export of the same article."""
    u = (raw or "").strip().lower()
    if "://" in u:
        u = u.split("://", 1)[1]
        if u.startswith("www."):
            u = u[4:]
    return u.rstrip("/")


def norm_category(text):
    c = (text or "").strip().lower()
    if c in CATEGORIES:
        return c
    return ALIASES.get(c)


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def build_prompt(items, body_chars):
    blocks = []
    for n, it in enumerate(items):
        blocks.append(f"[{n}] {it['domain']}\nHEADLINE: {it['title'][:220]}\n"
                      f"SUMMARY: {it['desc'][:200]}\nBODY: {it['body'][:body_chars]}")
    return INSTRUCTIONS + "\n\n".join(blocks)


def parse_labels(text):
    """Map article index -> (category, [also]). Tolerates fences, prose and truncated JSON."""
    out = {}
    if not text:
        return out
    blob = text.strip()
    if "{" in blob and "}" in blob:
        try:
            obj = json.loads(blob[blob.find("{"):blob.rfind("}") + 1])
            for d in obj.get("labels", []):
                cat = norm_category(d.get("c"))
                if cat:
                    also = [a for a in (norm_category(x) for x in (d.get("also") or []))
                            if a and a != cat]
                    out[int(d.get("i"))] = (cat, also)
        except Exception:
            out = {}
    if not out:
        for m in PAIR_RE.finditer(blob):
            cat = norm_category(m.group(2))
            if cat and int(m.group(1)) not in out:
                out[int(m.group(1))] = (cat, [])
    return out


class Ledger:
    """One row per article; state flips to 'labeled' the moment a batch response lands."""

    def __init__(self, path, model):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), timeout=60, isolation_level=None,
                                  check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS labels (
                key TEXT PRIMARY KEY, url TEXT, domain TEXT,
                category TEXT, category_also TEXT, model TEXT,
                state TEXT, attempts INTEGER DEFAULT 0, error TEXT, batch_id INTEGER,
                prompt_tokens INTEGER, completion_tokens INTEGER,
                labeled_at TEXT, updated_at TEXT)
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_labels_state ON labels(state)")

    def done_keys(self):
        with self.lock:
            return {r[0] for r in self.db.execute(
                "SELECT key FROM labels WHERE state='labeled'")}

    def counts(self):
        with self.lock:
            return dict(self.db.execute("SELECT state, COUNT(*) FROM labels GROUP BY state"))

    def record(self, items, result, batch_id):
        labels, error, usage = result
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = []
        for i, it in enumerate(items):
            hit = labels.get(i)
            if hit:
                rows.append((it["key"], it["url"], it["domain"], hit[0], "|".join(hit[1]),
                             self.model, "labeled", 1, "", batch_id,
                             usage.get("prompt_tokens"), usage.get("completion_tokens"),
                             now, now))
            else:
                rows.append((it["key"], it["url"], it["domain"], "", "",
                             self.model, "failed", 1, (error or "")[:300], batch_id,
                             usage.get("prompt_tokens"), usage.get("completion_tokens"),
                             "", now))
        with self.lock, self.db:
            self.db.executemany("""
                INSERT INTO labels (key,url,domain,category,category_also,model,state,attempts,
                                    error,batch_id,prompt_tokens,completion_tokens,
                                    labeled_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET
                    category=excluded.category, category_also=excluded.category_also,
                    model=excluded.model, state=excluded.state,
                    attempts=labels.attempts+1, error=excluded.error,
                    batch_id=excluded.batch_id,
                    prompt_tokens=excluded.prompt_tokens,
                    completion_tokens=excluded.completion_tokens,
                    labeled_at=excluded.labeled_at, updated_at=excluded.updated_at
            """, rows)
        return sum(1 for r in rows if r[6] == "labeled")

    def clear(self):
        with self.lock, self.db:
            self.db.execute("DELETE FROM labels")

    def read_labeled(self):
        with self.lock:
            return {r[0]: (r[1], r[2] or "") for r in self.db.execute(
                "SELECT key, category, category_also FROM labels WHERE state='labeled'")}


class LabelsCsv:
    """A flat label file appended per batch, so the labels exist even before the join."""

    def __init__(self, path, model):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.model = model
        fresh = not path.exists() or path.stat().st_size == 0
        self.fh = path.open("a", encoding="utf-8", newline="")
        self.w = csv.writer(self.fh)
        if fresh:
            self.w.writerow(["key", "domain", "category", "category_also",
                             "model", "labeled_at"])
        self.fh.flush()

    def write(self, items, labels):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.lock:
            for i, it in enumerate(items):
                hit = labels.get(i)
                if hit:
                    self.w.writerow([it["key"], it["domain"], hit[0],
                                     "|".join(hit[1]), self.model, now])
            self.fh.flush()

    def close(self):
        with self.lock:
            self.fh.close()


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.labeled = 0
        self.attempted = 0
        self.batches = 0
        self.requests = 0
        self.api_seconds = 0.0
        self.tokens = 0
        self.errors = {}

    def err(self, kind):
        with self.lock:
            self.errors[kind] = self.errors.get(kind, 0) + 1

    def line(self, ledger):
        with self.lock:
            el = time.time() - self.t0
            rate = self.labeled / el if el > 0 else 0
            per = self.api_seconds / self.requests if self.requests else 0
            errs = dict(self.errors)
        return (f"labeled {self.labeled:,}  attempted {self.attempted:,}  "
                f"batches {self.batches}  {rate:.1f} rows/s  api {per:.1f}s/req  "
                f"errors {errs}  ledger {ledger.counts()}")


def read_api_key(args):
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key:
        kf = Path(args.key_file)
        if not kf.is_file():
            sys.exit(f"No NVIDIA_API_KEY in the environment and {kf} does not exist.")
        key = kf.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit("The API key is empty.")
    return key


def make_caller(key, args, stats):
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}",
                            "Content-Type": "application/json"})
    # Default pool is 10 connections; 20 workers over that churns sockets every request.
    session.mount("https://", requests.adapters.HTTPAdapter(
        pool_connections=args.concurrency, pool_maxsize=args.concurrency))

    def call(items):
        body = {"model": args.model,
                "messages": [{"role": "user",
                              "content": build_prompt(items, args.body_chars)}],
                "max_tokens": min(4096, 32 * len(items) + 64),
                "temperature": args.temperature, "top_p": 0.7, "stream": False}
        if not args.thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        error = "retries-exhausted"
        usage = {}
        best = {}
        for attempt in range(args.retries):
            if stop.is_set():
                return {}, "stopped", usage
            with stats.lock:
                stats.requests += 1
            t0 = time.time()
            try:
                r = session.post(BASE_URL, json=body, timeout=args.timeout)
            except Exception as exc:
                error = type(exc).__name__
                stats.err(error)
                time.sleep(min(60, 2 ** attempt * 1.5))
                continue
            with stats.lock:
                stats.api_seconds += time.time() - t0
            if r.status_code == 429 or r.status_code >= 500 or r.status_code == 404:
                # A 404 from this gateway carries Nvcf-Error-Source: upstream_status and an
                # empty body — it is the load balancer dropping a request, not a bad model id.
                error = f"http-{r.status_code}"
                stats.err(error)
                time.sleep(min(90, 2 ** attempt * 3))
                continue
            if not r.ok:
                return {}, f"http-{r.status_code}: {r.text[:160]}", usage
            j = r.json()
            usage = j.get("usage") or {}
            with stats.lock:
                stats.tokens += usage.get("total_tokens", 0)
            content = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            labels = parse_labels(content)
            if len(labels) > len(best):
                best = labels
            if len(labels) >= max(1, int(len(items) * args.min_fill)):
                return labels, "", usage
            error = f"parsed {len(labels)}/{len(items)}"
            stats.err("parse-short")
            time.sleep(1.0)
        return best, error, usage

    return call


def iter_jobs(args, ledger, log_fn):
    """Stream step 3's accepted file once and slice the unlabeled rows into batch jobs.

    `readable.iter_readable` puts the paragraph breaks back: `clean()` collapses whitespace but keeps
    any other character, so reading the store raw would send ` ‖ ` into every prompt.
    """
    done = ledger.done_keys()
    log_fn(f"{len(done):,} rows already labeled in the ledger")
    batch, seen = [], 0
    for row in readable.iter_readable(args.input):
        seen += 1
        if args.max_rows and seen > args.max_rows:
            break
        key = url_key(row.get("news_url_clean") or "")
        if not key or key in done:
            continue
        batch.append({"key": key,
                      "url": row.get("news_url_clean", ""),
                      "domain": row.get("domain_final") or row.get("domain") or "",
                      "title": clean(row.get("title_clean")),
                      "desc": clean(row.get("description"))[:400],
                      "body": clean(row.get("content_clean"))})
        if len(batch) >= args.batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


stop = threading.Event()


def run(args, log_fh):
    key = read_api_key(args)
    ledger = Ledger(args.db, args.model)
    if args.redo:
        ledger.clear()
        if args.labels_csv.exists():
            args.labels_csv.unlink()
    csv_out = LabelsCsv(args.labels_csv, args.model)
    stats = Stats()
    stats.t0 = time.time()
    call = make_caller(key, args, stats)
    batch_id = [0]
    id_lock = threading.Lock()

    if args.dry_run:
        jobs = list(iter_jobs(args, ledger, lambda m: log(m, log_fh)))
        log(f"dry run: {len(jobs)} pending batches at batch-size {args.batch_size}", log_fh)
        if jobs:
            prompt = build_prompt(jobs[0], args.body_chars)
            log(f"first prompt: {len(prompt):,} chars (~{len(prompt) // 4:,} tokens) "
                f"for {len(jobs[0])} articles", log_fh)
            print(prompt[:1500])
        csv_out.close()
        return 0

    log(f"model={args.model} batch={args.batch_size} workers={args.concurrency} "
        f"thinking={'on' if args.thinking else 'off'} input={args.input.name}", log_fh)

    def worker(items):
        if stop.is_set():
            return
        result = call(items)
        with id_lock:
            batch_id[0] += 1
            bid = batch_id[0]
        won = ledger.record(items, result, bid)
        csv_out.write(items, result[0])
        with stats.lock:
            stats.batches += 1
            stats.labeled += won
            stats.attempted += len(items)

    hb = threading.Thread(target=_heartbeat, args=(ledger, stats, log_fh), daemon=True)
    hb.start()
    # Bounded submission: the feeder reads the CSV one batch at a time and blocks while
    # 2x the worker count is already in flight, so a 124k-row input never lands in RAM.
    slots = threading.Semaphore(args.concurrency * 2)

    def run_one(items):
        try:
            worker(items)
        except Exception as exc:
            log(f"batch failed: {type(exc).__name__}: {exc}", log_fh)
        finally:
            slots.release()

    pending = []
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for items in iter_jobs(args, ledger, lambda m: log(m, log_fh)):
                if stop.is_set():
                    break
                slots.acquire()
                pending.append(pool.submit(run_one, items))
            for f in pending:
                f.result()
    except KeyboardInterrupt:
        stop.set()
        log("interrupted — in-flight batches still land in the ledger", log_fh)
    finally:
        stop.set()
        hb.join(timeout=2)
        csv_out.close()
    log(stats.line(ledger), log_fh)
    log(f"{stats.tokens:,} tokens used this run", log_fh)
    return 0


def _heartbeat(ledger, stats, log_fh):
    while not stop.wait(30):
        log(stats.line(ledger), log_fh)


# The validation notebook renames the corpus columns it cleans; a join against its output would
# otherwise present the same feature under a new name and lose the ones it never carried.
RENAMED = {
    "article_url": "news_url_clean", "source": "domain", "title": "title_clean",
    "author": "author_clean", "time_published": "published_at_utc",
    "time_scraped": "scraped_at_utc", "body_text": "content_clean",
    "body_chars": "content_chars",
}


def missing_from_corpus(args, have, log_fn):
    """Stream the raw corpus and keep only the columns the validated input renamed away."""
    if not args.corpus:
        return [], {}
    if not Path(args.corpus).is_file():
        log_fn(f"corpus not found, nothing recovered: {args.corpus}")
        return [], {}
    raw_cols = readable.columns_in(args.corpus)
    want = [c for c in raw_cols if c not in have and c not in RENAMED]
    if not want:
        return [], {}
    table = {}
    for row in readable.iter_readable(args.corpus):
        key = url_key(row.get("article_url") or "")
        if key:
            table[key] = [row.get(c) or "" for c in want]
    log_fn(f"recovered {len(want)} corpus columns ({', '.join(want)}) over "
           f"{len(table):,} article rows")
    return want, table


def join(args, log_fh):
    """One streaming pass: every corpus column, every validated column, plus the labels.

    Step 4's handoff is the readable pair the other steps use: `labeled.accepted.csv` carries a
    category on every row, and `labeled.rejected.csv` is the unlabeled remainder - the pool the next
    `--join-only` (or a re-label) works through, with the same header so it concatenates back.
    """
    ledger = Ledger(args.db, args.model)
    labels = ledger.read_labeled()
    log(f"{len(labels):,} labels loaded from {args.db.name}", log_fh)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = readable.columns_in(args.input)
    want, table = missing_from_corpus(args, set(cols), log)
    extra = ["category", "category_also", "label_model", "labeled"]
    header = cols + want + extra
    dist, rows, missing, recovered = {}, 0, 0, 0

    def stamped():
        nonlocal rows, missing, recovered
        for row in readable.iter_readable(args.input):
            rows += 1
            key = url_key(row.get("news_url_clean") or "")
            hit = labels.get(key)
            if hit:
                row["category"], row["category_also"] = hit[0], hit[1]
                row["labeled"] = "yes"
                dist[hit[0]] = dist.get(hit[0], 0) + 1
            else:
                missing += 1
                row["category"], row["category_also"], row["labeled"] = "", "", "no"
            row["label_model"] = args.model
            back = table.get(key)
            if back:
                recovered += 1
                row.update(zip(want, back))
            else:
                for c in want:
                    row[c] = ""
            yield row

    pair = readable.split_readable(stamped(), header, lambda r: r["labeled"] == "yes", args.out)
    summary = {
        "input": str(args.input), "corpus": str(args.corpus),
        "out_accepted": str(pair["accepted_path"]), "out_rejected": str(pair["rejected_path"]),
        "ledger": str(args.db), "model": args.model, "columns": len(header),
        "recovered_corpus_columns": want,
        "renamed_by_validation": {k: v for k, v in RENAMED.items() if v in cols},
        "rows": rows, "labeled": rows - missing, "unlabeled": missing,
        "rows_matched_to_the_corpus": recovered,
        "category_distribution": {c: dist.get(c, 0) for c in CATEGORIES},
        "required_categories": {c: dist.get(c, 0) for c in REQUIRED},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"joined {rows:,} rows x {len(header)} cols  labeled={rows - missing:,} "
        f"unlabeled={missing:,} corpus-matched={recovered:,}", log_fh)
    for kind in ("accepted", "rejected"):
        man = pair[kind]
        p = Path(man.path)
        lines = readable.lines_in(p)
        log(f"step 4 {kind:9s} {man.rows:,} rows ({man.rows / max(1, pair['rows']):.1%}) -> {p.name}"
            f"  {p.stat().st_size / 1e6:.1f} MB, {lines:,} lines, "
            f"one-record-per-line={lines == man.rows + 1}", log_fh)
    for c in CATEGORIES:
        if dist.get(c):
            log(f"  {c:14s} {dist[c]:>7,}  ({dist[c] / max(1, rows - missing) * 100:.1f}%)",
                log_fh)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--labels-csv", default=str(DEFAULT_LABELS))
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS),
                    help="raw corpus CSV whose columns the validated input renamed away; "
                         "pass '' to join only the validated file")
    ap.add_argument("--model", default="nvidia/nemotron-3.5-bolt-e4b")
    ap.add_argument("--key-file", default=str(DEFAULT_KEY_FILE))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--body-chars", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--min-fill", type=float, default=0.75,
                    help="fraction of a batch that must come back labeled to accept it")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="only consider the first N input rows (0 = all)")
    ap.add_argument("--thinking", action="store_true",
                    help="let the model reason before answering (measurably slower)")
    ap.add_argument("--redo", action="store_true", help="clear the ledger and re-label")
    ap.add_argument("--dry-run", action="store_true", help="show the prompt, call nothing")
    ap.add_argument("--join-only", action="store_true", help="only rebuild the final CSV")
    args = ap.parse_args()
    for name in ("input", "out", "db", "labels_csv"):
        setattr(args, name, Path(getattr(args, name)))
    args.corpus = Path(args.corpus) if args.corpus else ""
    if not args.input.is_file():
        sys.exit(f"input not found: {args.input}")

    logs = ROOT / "4_labeling" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_fh = (logs / f"label_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log").open(
        "a", encoding="utf-8")
    log(f"input={args.input.name} model={args.model} corpus={getattr(args.corpus, 'name', '')} "
        f"-> {args.out}", log_fh)
    rc = 0
    try:
        if not args.join_only:
            rc = run(args, log_fh)
        if not args.dry_run:
            join(args, log_fh)
    finally:
        log_fh.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
