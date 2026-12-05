# 01 · Collect or import articles

[Open the executed notebook](01_collect.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Place the baseline source at `01_collect/run/source/labeled.accepted.csv`. The importer maps source fields including `article_id`, `news_url_clean`, `domain_final`, `title_clean`, `content_clean` and `category`. The category is the existing AI reference used to fit stage 07.

```powershell
python 01_collect/run/import_dataset.py
```

**Output** · `01_collect/run/input/scrapped_data.csv` contains article IDs, URLs, publisher domains, titles, bodies and reference metadata. Collection counts go to `01_collect/run/summary.json`.

For a fresh English-only crawl, use the [additional-corpus workflow](../README.md#additional-corpus--fresh-scrape-or-replay).
