"""Create the English-only clean-stage input from collection CSV and language audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTICLES = ROOT.parents[1] / "01_collect/run/input/scrapped_data.csv"
DEFAULT_AUDIT = ROOT / "incoming_language_audit.csv"
DEFAULT_OUTPUT = ROOT / "english_articles.csv"
CHUNK_SIZE = 5_000


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(articles: Path, audit: Path, output: Path) -> dict:
    language = pd.read_csv(audit, usecols=["article_id", "detected_language"], dtype=str)
    english_ids = set(language.loc[language.detected_language.eq("en"), "article_id"])
    temp = output.with_suffix(output.suffix + ".tmp")
    output.parent.mkdir(parents=True, exist_ok=True)
    if temp.exists():
        temp.unlink()
    input_rows = output_rows = 0
    category_counts: dict[str, int] = {}
    for chunk in pd.read_csv(articles, chunksize=CHUNK_SIZE, low_memory=False):
        input_rows += len(chunk)
        selected = chunk[chunk.article_id.astype(str).isin(english_ids)].copy()
        selected["detected_language"] = "en"
        selected.to_csv(temp, mode="a" if input_rows > len(chunk) else "w", index=False,
                        header=(input_rows == len(chunk)), encoding="utf-8")
        output_rows += len(selected)
        for key, count in selected.ai_reference_category.value_counts().items():
            category_counts[str(key)] = category_counts.get(str(key), 0) + int(count)
    temp.replace(output)
    result = {
        "schema_version": 1,
        "input_articles": str(articles.relative_to(ROOT.parents[1])),
        "input_articles_sha256": sha256(articles),
        "language_audit": str(audit.relative_to(ROOT.parents[1])),
        "language_audit_sha256": sha256(audit),
        "filter": "detected_language == en",
        "input_rows": input_rows,
        "english_rows": output_rows,
        "excluded_rows": input_rows - output_rows,
        "output": str(output.relative_to(ROOT.parents[1])),
        "output_sha256": sha256(output),
        "ai_reference_category_counts": category_counts,
        "label_usage": "metadata only; excluded from title/body cleaning rules and summary embedding/clustering",
    }
    (ROOT / "english_filter_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("input_rows", "english_rows", "excluded_rows", "ai_reference_category_counts")}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.articles.resolve(), args.audit.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
