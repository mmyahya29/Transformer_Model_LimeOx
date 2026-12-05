"""Detect article language with Lingua and create an auditable language handoff."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pandas as pd
from lingua import LanguageDetectorBuilder


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT.parents[1] / "01_collect/run/input/scrapped_data.csv"
DEFAULT_OUTPUT = ROOT / "incoming_language_audit.csv"
CHUNK_SIZE = 500
SAMPLE_BODY_CHARS = 1_200


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def detect(input_path: Path, output_path: Path) -> dict:
    detector = LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp.exists():
        temp.unlink()
    counts: Counter[str] = Counter()
    category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total = 0
    columns = ["article_id", "article_url", "source_domain", "ai_reference_category", "detected_language"]
    for chunk in pd.read_csv(input_path, chunksize=CHUNK_SIZE, low_memory=False):
        texts = [
            f"{title}. {body[:SAMPLE_BODY_CHARS]}".strip()
            for title, body in zip(chunk["title"].fillna(""), chunk["body"].fillna(""))
        ]
        detected = detector.detect_languages_in_parallel_of(texts)
        languages = [language.iso_code_639_1.name.lower() if language else "unknown" for language in detected]
        part = pd.DataFrame({
            "article_id": chunk["article_id"],
            "article_url": chunk["article_url"],
            "source_domain": chunk["source_domain"],
            "ai_reference_category": chunk["ai_reference_category"],
            "detected_language": languages,
        })[columns]
        part.to_csv(temp, mode="a" if total else "w", index=False, header=(total == 0), encoding="utf-8")
        counts.update(languages)
        for label, language in zip(part["ai_reference_category"], languages):
            category_counts[language][str(label)] += 1
        total += len(part)
        if total % 10_000 == 0:
            print(f"Language audit: {total:,} rows", flush=True)
    temp.replace(output_path)
    result = {
        "schema_version": 1,
        "detector": "Lingua 2.2.0 all supported languages; low-accuracy mode",
        "sample_text": f"title + first {SAMPLE_BODY_CHARS:,} body characters",
        "input": str(input_path.relative_to(ROOT.parents[1])),
        "input_sha256": sha256(input_path),
        "output": str(output_path.relative_to(ROOT.parents[1])),
        "output_sha256": sha256(output_path),
        "rows": total,
        "language_counts": dict(counts.most_common()),
        "english_rows": counts.get("en", 0),
        "non_english_or_unknown_rows": total - counts.get("en", 0),
        "english_only_rule": "detected_language == 'en'",
        "reference_category_by_language": {lang: dict(values) for lang, values in category_counts.items()},
    }
    (ROOT / "language_audit_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rows": total, "english_rows": result["english_rows"], "languages": dict(counts.most_common(20))}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    detect(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
