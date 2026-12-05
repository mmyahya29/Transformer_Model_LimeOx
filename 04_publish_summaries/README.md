# 04 · Publish the summaries

[Open the executed notebook](04_publish_summaries.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Stage 02 clean Parquet and stage 03 enriched Parquet. Publication checks the original rows, unique article IDs, NVIDIA provenance and four or five sentences per summary.

```powershell
python 04_publish_summaries/run/publish.py --export-csv
```

**Output** · `04_publish_summaries/run/summarized.parquet` is the canonical handoff. `summarized_data.csv` is the readable export and `publication.json` records the checks.
