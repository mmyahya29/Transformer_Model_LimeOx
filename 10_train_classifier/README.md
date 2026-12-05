# 10 · Train the classifier

[Open the executed notebook](10_train_classifier.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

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

To recompute the final held-out report with the retained checkpoint, set `$env:NEWS_RUN_NAME = "weighted_sqrt"` and run `python 10_train_classifier/run/evaluate.py`. Results are written under `10_train_classifier/run/evaluation/weighted_sqrt/`. The notebook reads the saved reports and compares completed runs.
