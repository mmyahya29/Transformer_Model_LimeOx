"""Validate the NVIDIA checkpoint and publish the canonical Parquet handoff."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
NIM = PROJECT / "03_nvidia_summarization/run"
sys.path.insert(0, str(NIM))
from summarize_articles import summary_sentences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-csv", action="store_true",
                        help="Also write an optional CSV mirror for manual inspection.")
    args = parser.parse_args()
    checkpoint = NIM / "clean_with_summaries.parquet"
    clean = pq.read_table(PROJECT / "02_clean/run/clean.parquet")
    enriched = pq.read_table(checkpoint)
    if not clean.equals(enriched.select(clean.column_names)):
        raise ValueError("Summary rows, order or original fields differ from the clean handoff.")
    metadata = enriched.select(["article_id", "summary", "summary_method", "summary_prompt_version"]).to_pandas()
    counts = metadata.summary.map(lambda text: len(summary_sentences(text or "")))
    if not (metadata.article_id.is_unique and counts.isin([4, 5]).all()
            and metadata.summary_method.eq("nvidia_nim").all()):
        raise ValueError("Publication requires a unique ID and a valid NVIDIA summary for every row.")
    # Preserve Parquet bytes so existing encoder manifests still identify this exact input.
    temp = OUT / "summarized.parquet.tmp"
    shutil.copyfile(checkpoint, temp)
    temp.replace(OUT / "summarized.parquet")
    if args.export_csv:
        import pyarrow.csv as csv
        temp_csv = OUT / "summarized_data.csv.tmp"
        csv.write_csv(enriched, temp_csv)
        temp_csv.replace(OUT / "summarized_data.csv")
    report = dict(records_received=len(metadata), summaries_with_4_or_5_sentences=len(metadata),
                  summaries_pending=0, sentence_counts=counts.value_counts().to_dict(),
                  summary_prompt_version_counts=metadata.summary_prompt_version.value_counts().to_dict())
    (OUT / "publication.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
