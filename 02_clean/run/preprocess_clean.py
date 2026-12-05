"""Clean the stage-01 JSONL corpus and publish the stage-02 Parquet handoff.

The implementation follows the project plan. It normalizes article URLs and text, removes
short publisher furniture from the package's own boilerplate rules, removes repeated closing
paragraphs per publisher, removes exact and conservative syndicated duplicates, assigns a
stable story group, and reserves train/validation/test membership by story group.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
import gzip
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, unquote, urlsplit, urlunsplit
import unicodedata

import matplotlib.pyplot as plt
import pandas as pd

from supescrapper.enrich import BOILERPLATE, DISCLOSURE


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "english_articles.csv"
OUTPUT = ROOT / "clean.parquet"
REJECTED = ROOT / "rejected.parquet"
MANIFEST = ROOT / "clean_manifest.json"
SUMMARY = ROOT / "clean_summary.csv"
FIGURE = ROOT / "cleaned_dataset_overview.png"

SPLIT_SEED = "limeox-story-split-v1"
MIN_BODY_CHARS = 400
MIN_PARAGRAPHS = 2
MIN_TITLE_CHARS = 8
MIN_TEMPLATE_REPEAT = 20
MAX_TEMPLATE_CHARS = 400
TAIL_WINDOW = 2
MAX_JUNK_LINE_CHARS = 200
MAX_DISCLOSURE_CHARS = 600
MAX_TEMPLATE_SHARE = 0.5
NEAR_DUPLICATE_THRESHOLD = 0.90

TRACKING_KEYS = {
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "ref", "ref_src",
    "igshid", "ocid", "cmpid", "campaign_id", "output", "_gl",
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value: str, length: int | None = None) -> str:
    value = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()
    return value if length is None else value[:length]


def normalize_url(value: str) -> str:
    """Return a stable URL key while preserving article path and meaningful query values."""
    try:
        parsed = urlsplit((value or "").strip())
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return ""
    host = parsed.hostname.lower()
    path = re.sub(r"/{2,}", "/", unquote(parsed.path or "/"))
    path = path.rstrip("/") or "/"
    pairs = []
    for key, val in parse_qsl(parsed.query, keep_blank_values=True):
        lower = key.lower()
        if lower.startswith(("utm_", "at_")) or lower in TRACKING_KEYS:
            continue
        pairs.append((key, val))
    pairs.sort()
    query = urlencode(pairs, doseq=True)
    return urlunsplit((parsed.scheme.lower(), host, path, query, ""))


def normalize_text(value: str, preserve_paragraphs: bool = False) -> tuple[str, int]:
    """Normalize Unicode, HTML entities and whitespace while counting replacement glyphs."""
    text = html.unescape(unicodedata.normalize("NFKC", str(value or "")))
    replacement_count = text.count("\ufffd")
    text = text.replace("\ufffd", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_paragraphs:
        paragraphs = [re.sub(r"\s+", " ", part).strip() for part in text.split("\n")]
        paragraphs = [part for part in paragraphs if part]
        return "\n".join(paragraphs), replacement_count
    return re.sub(r"\s+", " ", text).strip(), replacement_count


def paragraphs(body: str) -> list[str]:
    return [part.strip() for part in (body or "").split("\n") if part.strip()]


def body_hash(body: str) -> str:
    return digest(" ".join((body or "").casefold().split()))


def date_key(value: str) -> str:
    return (value or "")[:10]


def read_raw() -> list[dict]:
    rows = []
    if INPUT.suffix.lower() == ".csv":
        source_rows = pd.read_csv(INPUT, dtype=str, keep_default_na=False).to_dict(orient="records")
    else:
        with gzip.open(INPUT, "rt", encoding="utf-8") as stream:
            source_rows = [json.loads(line) for line in stream]
    for row in source_rows:
        if not row.get("body") and row.get("body_text"):
            row["body"] = row["body_text"]
        if not row.get("source_domain") and row.get("source"):
            row["source_domain"] = row["source"]
    for line_number, row in enumerate(source_rows, 1):
        article_url = str(row.get("article_url") or "").strip()
        url_normalized = normalize_url(article_url)
        host = urlsplit(url_normalized).hostname if url_normalized else ""
        title, title_replacements = normalize_text(row.get("title", ""))
        body, body_replacements = normalize_text(row.get("body", ""), preserve_paragraphs=True)
        raw_body = str(row.get("body") or "")
        source = str(row.get("source_domain") or "").strip().lower()
        rows.append({
            **row,
            "article_url": article_url,
            "url_normalized": url_normalized,
            "source_domain": host or source,
            "title": title,
            "body": body,
            "raw_body_chars": len(raw_body),
            "raw_paragraphs": len(paragraphs(raw_body)),
            "title_replacements": title_replacements,
            "body_replacements": body_replacements,
            "cleaning_flags": "unicode_replacement" if title_replacements + body_replacements else "",
            "_line_number": line_number,
        })
    return rows


def repeated_tails(rows: list[dict]) -> dict[str, set[str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        domain = row["source_domain"]
        for tail in paragraphs(row["body"])[-TAIL_WINDOW:]:
            if len(tail) <= MAX_TEMPLATE_CHARS:
                counts[(domain, tail)] += 1
    templates: dict[str, set[str]] = defaultdict(set)
    for (domain, tail), count in counts.items():
        if count >= MIN_TEMPLATE_REPEAT:
            templates[domain].add(tail)
    return dict(templates)


def strip_body(body: str, templates: set[str]) -> tuple[str, list[str]]:
    kept, dropped = [], []
    for paragraph in paragraphs(body):
        boilerplate = BOILERPLATE.search(paragraph)
        disclosure = DISCLOSURE.search(paragraph)
        if boilerplate and len(paragraph) <= MAX_JUNK_LINE_CHARS:
            dropped.append("boilerplate")
        elif disclosure and len(paragraph) <= MAX_DISCLOSURE_CHARS:
            dropped.append("disclosure")
        elif paragraph in templates:
            dropped.append("template_tail")
        else:
            kept.append(paragraph)
    if not kept or len(dropped) == 0:
        return body, dropped
    if sum(item == "template_tail" for item in dropped) > MAX_TEMPLATE_SHARE * max(1, len(paragraphs(body))):
        return body, []
    return "\n".join(kept), dropped


def apply_cleaning(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Return accepted rows, rejected rows and pass-level summaries."""
    pass_reports = []
    current = rows
    for pass_number in range(1, 9):
        templates = repeated_tails(current)
        changed = 0
        dropped_chars = 0
        next_rows = []
        for row in current:
            before = row["body"]
            after, dropped = strip_body(before, templates.get(row["source_domain"], set()))
            if dropped:
                changed += 1
                dropped_chars += len(before) - len(after)
                flags = set(filter(None, row["cleaning_flags"].split(";")))
                flags.update(dropped)
                row["cleaning_flags"] = ";".join(sorted(flags))
                row["body"] = after
            next_rows.append(row)
        ratio = changed / max(1, len(current))
        pass_reports.append({
            "pass": pass_number,
            "rows": len(current),
            "rows_changed": changed,
            "ratio": ratio,
            "templates": sum(len(values) for values in templates.values()),
            "domains_with_templates": len(templates),
            "chars_removed": dropped_chars,
        })
        current = next_rows
        if ratio < 0.005:
            break

    accepted, rejected = [], []
    seen_urls: dict[str, dict] = {}
    seen_bodies: dict[str, dict] = {}
    story_candidates: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in current:
        row["clean_body_chars"] = len(row["body"])
        row["clean_paragraphs"] = len(paragraphs(row["body"]))
        # Unicode and whitespace normalization can expand a handful of rows by a few characters.
        # `removed_chars` measures text removed by cleaning, so normalization-only expansion is zero.
        row["removed_chars"] = max(0, row["raw_body_chars"] - row["clean_body_chars"])
        row["body_hash"] = body_hash(row["body"])
        reason = ""
        duplicate_of = ""
        if not row["url_normalized"]:
            reason = "invalid_url"
        elif row["source_domain"] != (urlsplit(row["url_normalized"]).hostname or ""):
            reason = "source_domain_mismatch"
        elif len(row["title"]) < MIN_TITLE_CHARS:
            reason = "short_title"
        elif len(row["body"]) < MIN_BODY_CHARS:
            reason = "short_body"
        elif row["clean_paragraphs"] < MIN_PARAGRAPHS:
            reason = "single_paragraph"
        elif row["url_normalized"] in seen_urls:
            reason = "duplicate_url"
            duplicate_of = seen_urls[row["url_normalized"]]["article_id"]
        elif row["body_hash"] in seen_bodies:
            reason = "duplicate_body"
            duplicate_of = seen_bodies[row["body_hash"]]["article_id"]

        candidate_key = (re.sub(r"\s+", " ", row["title"].casefold()), date_key(row.get("published_at", "")))
        group_id = digest(f"{row['url_normalized']}|{row['body_hash']}", 24)
        if not reason:
            for representative in story_candidates[candidate_key]:
                if representative["source_domain"] == row["source_domain"]:
                    continue
                left, right = representative["body"][:6000], row["body"][:6000]
                # A ratio this high is impossible when the compared lengths diverge too far.
                if min(len(left), len(right)) / max(1, max(len(left), len(right))) < NEAR_DUPLICATE_THRESHOLD:
                    continue
                # Keep the same threshold while enabling difflib's default popular-token
                # heuristic; disabling it made the 68k replacement corpus pathologically slow.
                similarity = SequenceMatcher(None, left, right).ratio()
                if similarity >= NEAR_DUPLICATE_THRESHOLD:
                    reason = "duplicate_story"
                    duplicate_of = representative["article_id"]
                    group_id = representative["story_group_id"]
                    break
            if not reason:
                story_candidates[candidate_key].append({
                    "article_id": row["article_id"],
                    "source_domain": row["source_domain"],
                    "body": row["body"],
                    "story_group_id": group_id,
                })

        row["story_group_id"] = group_id
        row["duplicate_of_article_id"] = duplicate_of
        if reason:
            row["reject_reason"] = reason
            rejected.append(row)
            continue
        seen_urls[row["url_normalized"]] = row
        seen_bodies[row["body_hash"]] = row
        bucket = int(digest(f"{SPLIT_SEED}|{group_id}")[:8], 16) % 100
        row["split"] = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        row["reject_reason"] = ""
        accepted.append(row)

    return accepted, rejected, pass_reports


def output_columns() -> list[str]:
    return [
        "article_id", "article_url", "url_normalized", "source_domain", "title", "body",
        "published_at", "author_id", "publisher_post_id", "fetched_at", "requested_url", "final_url",
        "http_status", "fetch_method", "content_source", "rights_url", "raw_body_chars", "clean_body_chars",
        "raw_paragraphs", "clean_paragraphs", "removed_chars", "cleaning_flags", "body_hash",
        "story_group_id", "split", "duplicate_of_article_id", "reject_reason", "detected_language",
        "ai_reference_category", "ai_reference_category_also",
    ]


def write_parquet(rows: list[dict], path: Path) -> None:
    frame = pd.DataFrame([{column: row.get(column, "") for column in output_columns()} for row in rows])
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temp, index=False, compression="zstd")
    temp.replace(path)


def make_summary(raw_rows: list[dict], accepted: list[dict], rejected: list[dict], pass_reports: list[dict]) -> dict:
    raw_by_domain = Counter(row["source_domain"] for row in raw_rows)
    clean_by_domain = Counter(row["source_domain"] for row in accepted)
    rejected_by_reason = Counter(row["reject_reason"] for row in rejected)
    split_counts = Counter(row["split"] for row in accepted)
    summary_rows = []
    for domain in sorted(raw_by_domain):
        summary_rows.append({
            "source_domain": domain,
            "raw_rows": raw_by_domain[domain],
            "clean_rows": clean_by_domain[domain],
            "rejected_rows": raw_by_domain[domain] - clean_by_domain[domain],
        })
    pd.DataFrame(summary_rows).to_csv(SUMMARY, index=False)
    return {
        "raw_rows": len(raw_rows),
        "clean_rows": len(accepted),
        "rejected_rows": len(rejected),
        "raw_by_domain": dict(raw_by_domain),
        "clean_by_domain": dict(clean_by_domain),
        "rejected_by_reason": dict(rejected_by_reason),
        "split_counts": dict(split_counts),
        "pass_reports": pass_reports,
    }


def make_visuals(raw_rows: list[dict], accepted: list[dict], rejected: list[dict], summary: dict) -> None:
    domains = sorted(summary["raw_by_domain"], key=lambda domain: summary["raw_by_domain"][domain], reverse=True)
    raw_values = [summary["raw_by_domain"][domain] for domain in domains]
    clean_values = [summary["clean_by_domain"].get(domain, 0) for domain in domains]
    reasons = sorted(summary["rejected_by_reason"].items(), key=lambda item: item[1], reverse=True)
    raw_lengths = [row["raw_body_chars"] for row in raw_rows]
    clean_lengths = [row["clean_body_chars"] for row in accepted]
    split_counts = summary["split_counts"]

    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    figure.suptitle("LimeOX stage 02 cleaning overview", fontsize=18, fontweight="bold")

    axis = axes[0, 0]
    positions = range(len(domains))
    axis.bar([p - 0.18 for p in positions], raw_values, width=0.36, label="Raw", color="#9aa7ad")
    axis.bar([p + 0.18 for p in positions], clean_values, width=0.36, label="Clean", color="#1c8b79")
    axis.set_title("Rows by source")
    axis.set_ylabel("Articles")
    axis.set_xticks(list(positions), [domain.replace("www.", "") for domain in domains], rotation=20, ha="right")
    axis.legend(frameon=False)

    axis = axes[0, 1]
    if reasons:
        labels, values = zip(*reasons)
        axis.barh(list(labels)[::-1], list(values)[::-1], color="#b65d3a")
    else:
        axis.text(0.5, 0.5, "No rows rejected", ha="center", va="center", transform=axis.transAxes)
        axis.set_xlim(0, 1)
    axis.set_title("Rejected rows by reason")
    axis.set_xlabel("Articles")

    axis = axes[1, 0]
    axis.hist(raw_lengths, bins=60, alpha=0.55, label="Raw", color="#9aa7ad", log=True)
    axis.hist(clean_lengths, bins=60, alpha=0.55, label="Clean", color="#1c8b79", log=True)
    axis.set_xscale("log")
    axis.set_title("Body length distribution")
    axis.set_xlabel("Characters, logarithmic scale")
    axis.set_ylabel("Rows, logarithmic count")
    axis.legend(frameon=False)

    axis = axes[1, 1]
    split_labels = ["train", "validation", "test"]
    split_values = [split_counts.get(label, 0) for label in split_labels]
    axis.bar(split_labels, split_values, color=["#385393", "#8b6bb1", "#b65d3a"])
    axis.set_title("Reserved story-group split")
    axis.set_ylabel("Clean articles")
    for index, value in enumerate(split_values):
        axis.text(index, value, f"{value:,}", ha="center", va="bottom")

    figure.savefig(FIGURE, dpi=180)
    plt.close(figure)


def run_pipeline() -> dict:
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)
    raw_rows = read_raw()
    accepted, rejected, pass_reports = apply_cleaning(raw_rows)
    rejected_path = OUTPUT.with_name("rejected.parquet")
    manifest_path = OUTPUT.with_name("clean_manifest.json")
    summary_path = OUTPUT.with_name("clean_summary.csv")
    figure_path = OUTPUT.with_name("cleaned_dataset_overview.png")
    write_parquet(accepted, OUTPUT)
    write_parquet(rejected, rejected_path)
    summary = make_summary(raw_rows, accepted, rejected, pass_reports)
    make_visuals(raw_rows, accepted, rejected, summary)
    try:
        input_reference = INPUT.relative_to(ROOT.parents[1]).as_posix()
    except ValueError:
        # Keep custom inputs reproducible even when they are outside the project tree.
        input_reference = str(INPUT)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": input_reference,
        "input_sha256": sha256_file(INPUT),
        "output": OUTPUT.name,
        "output_sha256": sha256_file(OUTPUT),
        "rejected_output": REJECTED.name,
        "rejected_output_sha256": sha256_file(REJECTED),
        "cleaning_rules": {
            "min_title_chars": MIN_TITLE_CHARS,
            "min_body_chars": MIN_BODY_CHARS,
            "min_paragraphs": MIN_PARAGRAPHS,
            "min_template_repeat": MIN_TEMPLATE_REPEAT,
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
            "split_seed": SPLIT_SEED,
        },
        **summary,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    global INPUT, OUTPUT, REJECTED, MANIFEST, SUMMARY, FIGURE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="Also write a full CSV mirror (Parquet is the default handoff).",
    )
    args = parser.parse_args()
    INPUT, OUTPUT = args.input.resolve(), args.output.resolve()
    REJECTED = OUTPUT.with_name("rejected.parquet")
    MANIFEST = OUTPUT.with_name("clean_manifest.json")
    SUMMARY = OUTPUT.with_name("clean_summary.csv")
    FIGURE = OUTPUT.with_name("cleaned_dataset_overview.png")
    manifest = run_pipeline()
    if args.export_csv:
        import pyarrow.csv as csv
        import pyarrow.parquet as pq
        csv.write_csv(pq.read_table(OUTPUT), OUTPUT.with_name("clean_data.csv"))
    print(json.dumps({key: manifest[key] for key in ("raw_rows", "clean_rows", "rejected_rows", "clean_by_domain", "rejected_by_reason", "split_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
