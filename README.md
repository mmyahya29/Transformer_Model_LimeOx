# News article categorization

Run stages 01–10 in order to rebuild the baseline from articles with reference categories. To classify an English summary with the retained RoBERTa model, go directly to **Stage 10 · Predict**. To process new, unlabeled scrapes with the frozen category model, use the **additional corpus** route below. [Experiment history and results](summary.md)

## Setup

Run these commands in PowerShell from the repository root. The pinned environment is Python 3.12 on Windows. Configure the Git notebook filter before staging any notebooks so saved outputs and attachments stay local.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
git config --local filter.assessment-notebook.clean "python tools/notebook_source.py"
git config --local filter.assessment-notebook.smudge cat
git config --local filter.assessment-notebook.required true
python -m pip install -r requirements.txt
```

For live collection, install the pinned scraper and apply the English filter once on a new checkout.

```powershell
git clone https://github.com/mmyahya29/supescrapper.git 01_collect/run/supescrapper
git -C 01_collect/run/supescrapper checkout 71579d2e950178c891b8cad187c0fc8977d7b6a7
git -C 01_collect/run/supescrapper apply ../english_filter.patch
python -m pip install -e "./01_collect/run/supescrapper[ui,async,impersonate]"
```

The root `requirements.txt` installs the pinned pipeline and scraper dependencies. The editable install above adds the patched collection command. Articles and trained weights are supplied separately. For an assessment using the retained classifier, install the dependencies, restore the checkpoint and tokenizer, and use **Stage 10 · Predict**. Only live NVIDIA summarization needs a key.

### Configure your environment

From the repository root, create your private file once, enter your own values in the editor, then load it before starting Python or Jupyter. Run the last command again when you open a new terminal. Empty values and comments are skipped.

```powershell
Copy-Item .env.example .env
notepad .env
.\tools\load-env.ps1 -Path .env
```

The [root template](.env.example) covers `NVIDIA_API_KEY` and optional batch selectors. Stage-specific templates are available for [collection](01_collect/.env.example), [summarization](03_nvidia_summarization/.env.example), [splitting](09_split_dataset/.env.example), [training](10_train_classifier/.env.example), [evaluation](11_evaluate_report/.env.example) and [cloud runs](cloud/.env.example). To use one, copy it to `.env` in the same folder and pass that file’s path to `load-env.ps1`. Stage 03 also supports a [single-line key file](03_nvidia_summarization/NVIDIA_API.env.example): copy it to `03_nvidia_summarization/NVIDIA_API.env` and replace its entire contents with your key. The summarizer reads that fallback directly. Git excludes populated environment files and both `.venv/` and `venv/`.

## 01 · Collect or import articles

**Input** · Place the baseline source at `01_collect/run/source/labeled.accepted.csv`. The importer maps source fields including `article_id`, `news_url_clean`, `domain_final`, `title_clean`, `content_clean` and `category`. The category is the existing AI reference used to fit stage 07.

```powershell
python 01_collect/run/import_dataset.py
```

**Output** · `01_collect/run/input/scrapped_data.csv` contains article IDs, URLs, publisher domains, titles, bodies and reference metadata. Collection counts go to `01_collect/run/summary.json`.

## 02 · Clean and group English articles

**Input** · The stage 01 CSV. Detect language, keep English articles, normalize URLs and paragraphs, reject short or duplicate stories, and assign story groups.

```powershell
python 02_clean/run/detect_english.py
python 02_clean/run/filter_english.py
python 02_clean/run/preprocess_clean.py
```

**Output** · `02_clean/run/clean.parquet` feeds stage 03. The same directory contains `incoming_language_audit.csv`, `english_articles.csv`, `rejected.parquet` and `clean_manifest.json`.

## 03 · Summarize with NVIDIA NIM

**Input** · Stage 02 clean Parquet, `NVIDIA_API_KEY` and `03_nvidia_summarization/run/summarization_config.json`. The summarizer sends the title and body and validates each summary. Rerun the same command to resume from the ledger.

```powershell
python 03_nvidia_summarization/run/summarize_articles.py --run
```

**Output** · `03_nvidia_summarization/run/summaries_new_corpus.sqlite3` stores responses. `clean_with_summaries.parquet` in the same directory joins them to articles. For an exact historical replay, restore the original ledger and join its model responses:

```powershell
python 03_nvidia_summarization/run/summarize_articles.py --join-only --merge-models nvidia/nemotron-3.5-bolt-e4b mistralai/mistral-large-4-1t-a52b
```

## 04 · Publish the summaries

**Input** · Stage 02 clean Parquet and stage 03 enriched Parquet. Publication checks the original rows, unique article IDs, NVIDIA provenance and four or five sentences per summary.

```powershell
python 04_publish_summaries/run/publish.py --export-csv
```

**Output** · `04_publish_summaries/run/summarized.parquet` is the canonical handoff. `summarized_data.csv` is the readable export and `publication.json` records the checks.

## 05 · Explore the corpus

**Input** · Collection, language audit, clean articles and published summaries. Inspect publisher coverage, retention, text lengths and category counts.

```powershell
python -m jupyter nbconvert --execute --ExecutePreprocessor.timeout=-1 --to notebook --inplace 05_explore_data/run/explore.ipynb
```

**Output** · Tables and figures in the executed notebook and its plots directory. Stage 06 reads the published articles directly.

## 06 · Embed the summaries

**Input** · Stage 04 published Parquet. Run both encoders for the stage 07 model comparison. Only the summary enters the encoder. The encoder files must be available locally or downloadable on first use.

```powershell
python 06_embed_summaries/run/features.py
python 06_embed_summaries/run/features.py --model BAAI/bge-small-en-v1.5 --output-dir 06_embed_summaries/run/vectors/candidates/bge-small-en-v1.5
```

**Output** · MiniLM files under `06_embed_summaries/run/vectors/` and BGE files under its `candidates/bge-small-en-v1.5/` directory. Each contains `embeddings.npy`, `embedding_index.csv`, `processed_data.csv` and `feature_summary.json`. Keep each index with its matrix.

## 07 · Fit or apply the ten-category model

**Input for fitting** · Both stage 06 matrices, their IDs, the baseline story partitions and AI reference categories. The fit compares candidate representations and learns one prototype per category.

```powershell
python 07_fit_clusters/run/main.py
```

**Output** · `07_fit_clusters/run/category_prototypes/model.pt`, its `encoders/`, assignment audit, fit metrics and `07_fit_clusters/run/cluster_ids.csv`.

**Apply to new summaries** · Restore the fitted stage 07 model and its encoder directory. Give the predictor a CSV with a `summary` column. It preserves the input columns and appends `cluster`, `category`, `score` and `passes_threshold`.

```powershell
python 07_fit_clusters/run/category_prototypes/predict.py --input summaries.csv --output labeled.csv
```

## 08 · Publish cluster names and final labels

**Input** · Stage 07 numeric assignments, fitted category map and assignment audit. Use the model’s ordered category names as the targets for the transformer.

```powershell
python 08_name_clusters/run/name_clusters.py
```

**Output** · `08_name_clusters/run/article_assignments.csv`, `cluster_names.csv` and `category_metrics.csv`. Inspect assignments in `08_name_clusters/run/ten_cluster_visualization.ipynb`.

## 09 · Split by category and story group

**Input** · Stage 08 assignments and stage 06 BGE `processed_data.csv`. Allocate each category approximately 80/10/10, keeping each story group in one partition. Balance only the training partition when building a continuation.

```powershell
python 09_split_dataset/run/build_splits.py
```

**Output** · `09_split_dataset/run/train.csv`, `val.csv` and `test.csv` with article ID, story group, summary, label and label ID. Inspect class support in `09_split_dataset/run/post_split_eda.ipynb`.

## 10 · Train the classifier

**Input** · Stage 09 split CSVs, the RoBERTa base encoder and the JSON training profile. The model tokenizes summaries directly. Use the following command for a baseline run or to resume its saved checkpoint.

```powershell
python -u 10_train_classifier/run/train.py --config 10_train_classifier/run/train_config.json
```

**Output** · Under `10_train_classifier/run/artifacts/weighted_sqrt/`, `best_model.pt` and `tokenizer/` serve predictions. `resume_checkpoint.pt` restores the optimizer and training position. `training_history.csv`, class reports and confusion matrices record results. To monitor from a second shell:

```powershell
Get-Content 10_train_classifier/run/artifacts/weighted_sqrt/progress.jsonl -Tail 5 -Wait
```

### Stage 10 · Predict with the retained epoch-3 model

Restore `best_model.pt` and its sibling `tokenizer/` to the artifact directory above. The default CLI uses those files and reads the class order from the checkpoint. It fetches the base encoder architecture config on first use if necessary. For offline use add `--encoder-config PATH` pointing to a local directory containing RoBERTa’s matching `config.json`. Use stage 03 to summarize a raw article first.

```powershell
python 10_train_classifier/run/predict.py --summary "The striker scored twice in the league final. His team won the championship after extra time." --summary "Crude oil production fell as refiners scheduled maintenance. Energy companies reported lower output from several fields."
```

**Output** · One JSON line per input in order, with `label_id`, `category` and the winning softmax `score`. For a different completed run, pass `--checkpoint path/to/best_model.pt` with its matching tokenizer nearby. This command performs inference without training or requiring the stage 07 model.

The retained checkpoint classified the first example as **sports** (ID 2, score 0.9131) and the second as **energy** (ID 8, score 0.9721) on CPU. Scores describe the model's preference among the ten labels.

### Classify an existing scrape without rebuilding the models

Place your accepted **English** CSV at `incoming/articles.csv`. Give each row an `article_id`, `article_url`, `source_domain` (or `source`), `title` and `body` (or `body_text`), preserving paragraph breaks. With stage 03 credentials and the retained stage 10 assets available, run:

```powershell
New-Item -ItemType Directory -Force incoming/work | Out-Null
python 02_clean/run/preprocess_clean.py --input incoming/articles.csv --output incoming/work/clean.parquet
python 03_nvidia_summarization/run/summarize_articles.py --run --input incoming/work/clean.parquet --ledger-file incoming/work/summaries.sqlite3 --output incoming/work/summarized.parquet
python 10_train_classifier/run/predict.py --parquet incoming/work/summarized.parquet | Set-Content -Encoding utf8 incoming/work/predictions.jsonl
```

Each prediction includes the source article ID. If you already have stage 04 output, pass `04_publish_summaries/run/summarized.parquet` directly to the last command. Missing summaries must be completed before classification.

## Additional corpus · Fresh scrape or replay

- **Fresh crawl** · Restore the baseline inputs and fitted stage 07 assets, configure NVIDIA access, then run `python -m jupyter lab reproduce_fresh_100k_batches.ipynb`. Run its cells in order. The master uses the checked-in publisher list, targets 100,000 accepted English articles, exports five batches, and processes them through splitting and training-only balancing. Keep the default `STOP_BEFORE_TRAINING=True` to inspect those outputs first. New live crawls and new NIM calls can produce different content.
- **Historical snapshot** · Restore the five accepted CSVs listed in `01_collect/run/additional_100k/accepted_snapshot.json`. Run `python 01_collect/run/additional_100k/reproduce_snapshot.py` to verify and rebuild the 98,582-row export. To process those rows with the frozen teacher, open `python -m jupyter lab reproduce_additional_100k_batches.ipynb`; run it in batch ID order with `NEWS_BATCH_ID=batch_0001` through `batch_0005` set in the launching environment. Each batch writes stage outputs under `run/additional_100k/<batch_id>/`.
- **Real-article continuation** · After all five historical batch splits exist, run the commands below. They publish combined files, select eligible real articles, keep the original validation set for comparison and initialize training from the separately restored epoch-3 weights. The continuation writes to `10_train_classifier/run/artifacts/real_article_ce_epoch3/`.

```powershell
python 09_split_dataset/run/additional_100k/consolidate_batches.py
python 09_split_dataset/run/prepare_real_continuation.py
python -u 10_train_classifier/run/train.py --config 10_train_classifier/run/real_article_ce_epoch3.json
```
