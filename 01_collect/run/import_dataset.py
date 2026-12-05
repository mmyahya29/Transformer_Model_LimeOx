"""Normalize the supplied accepted-article CSV into the collection handoff."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "source" / "labeled.accepted.csv"
DEFAULT_OUTPUT = ROOT / "input" / "scrapped_data.csv"
DEFAULT_MANIFEST = ROOT / "summary.json"
CHUNK_SIZE = 5_000
OUTPUT_COLUMNS = [
    "article_id", "article_url", "source_domain", "title", "description", "body",
    "published_at", "author_id", "ai_reference_category", "ai_reference_category_also",
]


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_chunk(frame: pd.DataFrame) -> pd.DataFrame:
    """Map source dataset fields to stable project collection names."""
    def text_column(name: str, fallback: str = "") -> pd.Series:
        if name not in frame:
            return pd.Series([fallback] * len(frame), index=frame.index, dtype="string")
        return frame[name].astype("string").fillna(fallback)

    url = text_column("news_url_clean").str.strip()
    domains = text_column("domain_final").str.strip().str.lower()
    for i, value in enumerate(url):
        if not domains.iat[i]:
            try:
                domains.iat[i] = (urlsplit(value).hostname or "").lower()
            except ValueError:
                domains.iat[i] = ""

    body = text_column("content_clean")
    # The supplied corpus uses U+2016 as its paragraph delimiter.
    body = body.str.replace("\u2016", "\n", regex=False)
    return pd.DataFrame({
        "article_id": text_column("article_id"),
        "article_url": url,
        "source_domain": domains,
        "title": text_column("title_clean"),
        "description": text_column("description"),
        "body": body,
        "published_at": text_column("published_at_utc"),
        "author_id": text_column("author_clean"),
        # This is an existing AI annotation; it is metadata only, never a model input.
        "ai_reference_category": text_column("category").str.strip().str.lower(),
        "ai_reference_category_also": text_column("category_also"),
    })[OUTPUT_COLUMNS]


def run(source: Path, output: Path, manifest_path: Path) -> dict:
    required = {"article_id", "news_url_clean", "domain_final", "title_clean", "content_clean", "category"}
    available = set(pd.read_csv(source, nrows=0).columns)
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    if temp.exists():
        temp.unlink()
    rows = 0
    categories: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    for chunk in pd.read_csv(source, chunksize=CHUNK_SIZE, low_memory=False):
        mapped = normalize_chunk(chunk)
        mapped.to_csv(temp, mode="a" if rows else "w", index=False, header=(rows == 0), encoding="utf-8")
        rows += len(mapped)
        categories.update(mapped["ai_reference_category"].value_counts().to_dict())
        domains.update(mapped["source_domain"].value_counts().to_dict())
    temp.replace(output)
    result = {
        "schema_version": 2,
        "collection_mode": "imported_source_corpus_represented_as_collection_output",
        "input": str(source),
        "input_sha256": file_sha256(source),
        "output": str(output.relative_to(ROOT)),
        "output_sha256": file_sha256(output),
        "rows": rows,
        "columns": OUTPUT_COLUMNS,
        "ai_reference_category_counts": dict(categories.most_common()),
        "top_source_domains": dict(domains.most_common(30)),
        "label_provenance": "incoming category labels were generated with NVIDIA Nemotron and labeled=yes",
        "label_usage": "Primary AI categories supervise the stage 07 prototype fit on training rows and support evaluation. Only summary text enters the encoder.",
        "text_features": ["summary"],
    }
    manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    result = run(args.input.resolve(), args.output.resolve(), args.manifest.resolve())
    print(json.dumps({k: result[k] for k in ("collection_mode", "rows", "output", "ai_reference_category_counts")}, indent=2))


if __name__ == "__main__":
    main()
