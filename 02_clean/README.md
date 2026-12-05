# 02 · Clean and group English articles

[Open the executed notebook](02_clean.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · The stage 01 CSV. Detect language, keep English articles, normalize URLs and paragraphs, reject short or duplicate stories, and assign story groups.

```powershell
python 02_clean/run/run.py
```

**Output** · `02_clean/run/clean.parquet` feeds stage 03. The same directory contains `incoming_language_audit.csv`, `english_articles.csv`, `rejected.parquet` and `clean_manifest.json`.
