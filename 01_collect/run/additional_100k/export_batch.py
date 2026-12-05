"""Create an immutable, disjoint CSV batch from the live Supescrapper ledger.

The scrape can keep writing while this script opens a read-only SQLite snapshot.
Each URL is claimed once in batch_registry.sqlite3; rerunning a completed batch
verifies its input hash and leaves its CSV untouched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_LEDGER = HERE / "scrape_ledger.db"
BATCH_DIR = HERE / "batches"
REGISTRY = BATCH_DIR / "batch_registry.sqlite3"
FIELDS = ["article_id", "article_url", "source", "source_url", "title", "body_text", "time_scraped"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def init_registry(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS claims (url_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS batches (batch_id TEXT PRIMARY KEY, rows INTEGER NOT NULL, csv_sha256 TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-id", required=True, help="Stable ID such as batch_0001")
    ap.add_argument("--batch-size", type=int, default=20_000)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--batch-dir", type=Path, default=BATCH_DIR,
                    help="directory for immutable batch files and registry")
    ap.add_argument("--remaining", action="store_true",
                    help="Export every remaining accepted row, allowing a partial final batch")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")

    batch_dir = args.batch_dir.resolve()
    batch_dir.mkdir(parents=True, exist_ok=True)
    registry = batch_dir / "batch_registry.sqlite3"
    out = batch_dir / f"{args.batch_id}.csv"
    manifest = batch_dir / f"{args.batch_id}.manifest.json"
    reg = sqlite3.connect(registry, timeout=30)
    init_registry(reg)
    existing = reg.execute("SELECT rows,csv_sha256 FROM batches WHERE batch_id=?", (args.batch_id,)).fetchone()
    if existing:
        if not out.is_file() or digest(out) != existing[1]:
            raise RuntimeError(f"Batch {args.batch_id} is registered but its CSV is missing or changed.")
        print(json.dumps({"batch_id": args.batch_id, "rows": existing[0], "path": str(out),
                          "sha256": existing[1], "status": "already_exported"}, indent=2))
        return
    if out.exists() or manifest.exists():
        raise RuntimeError(f"Unregistered output already exists for {args.batch_id}; inspect it before continuing.")

    ledger_path = args.ledger.resolve()
    if not ledger_path.is_file():
        raise FileNotFoundError(ledger_path)
    uri = f"file:{ledger_path.as_posix()}?mode=ro"
    source = sqlite3.connect(uri, uri=True, timeout=30)
    source.row_factory = sqlite3.Row
    source.execute("BEGIN")  # Pin one consistent read view while the crawler writes.
    rows = source.execute(
        "SELECT url_key,article_id,article_url,source,source_url,title,body_text,time_scraped "
        "FROM pages WHERE enrich_state='ok' AND length(trim(coalesce(title,'')))>0 "
        "AND length(trim(coalesce(body_text,'')))>0 ORDER BY coalesce(time_scraped,''),url_key"
    )
    reg.execute("BEGIN IMMEDIATE")
    used = {row[0] for row in reg.execute("SELECT url_key FROM claims")}
    selected = []
    previously_accepted = 0
    for row in rows:
        if row["url_key"] in used:
            previously_accepted += 1
            continue
        selected.append(row)
        if not args.remaining and len(selected) == args.batch_size:
            break
    if args.remaining and previously_accepted != len(used):
        raise ValueError("Previously claimed URLs differ from the accepted ledger. Inspect before freezing.")
    if not selected or (not args.remaining and len(selected) < args.batch_size):
        reg.rollback()
        raise RuntimeError(f"Only {len(selected):,} unclaimed accepted English rows are available; "
                           f"need {args.batch_size:,}.")

    tmp = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{args.batch_id}.", suffix=".csv.tmp", dir=batch_dir)
        tmp = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in selected:
                writer.writerow({field: row[field] for field in FIELDS})
            f.flush()
            os.fsync(f.fileno())
        csv_hash = digest(tmp)
        reg.executemany("INSERT INTO claims(url_key,batch_id) VALUES (?,?)",
                        [(row["url_key"], args.batch_id) for row in selected])
        reg.execute("INSERT INTO batches(batch_id,rows,csv_sha256) VALUES (?,?,?)",
                    (args.batch_id, len(selected), csv_hash))
        reg.commit()
        os.replace(tmp, out)
        data = {"batch_id": args.batch_id, "rows": len(selected), "ledger": str(ledger_path),
                "selection": "accepted English rows ordered by time_scraped then url_key; one SQLite read snapshot",
                "claimed_url_count": len(selected), "csv_sha256": csv_hash,
                "registry": str(registry)}
        manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(json.dumps({**data, "path": str(out), "status": "exported"}, indent=2))
    except Exception:
        reg.rollback()
        if tmp and tmp.exists():
            tmp.unlink()
        raise
    finally:
        source.rollback()
        source.close()
        reg.close()


if __name__ == "__main__":
    main()
