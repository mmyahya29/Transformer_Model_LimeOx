# News article categorization

Classify an English news summary into one of six sections with RoBERTa. The selected checkpoint achieved **91.26% test accuracy and 90.62% macro-F1** on 17,669 articles labeled by the cluster model. The [project summary](summary.md) explains the experiments, their evaluation sets and the decision to merge categories.

## Setup

Run the following in PowerShell at the repository root on Windows with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Git contains the code, configuration templates and notebooks with saved assessment results. Restore private article data for the steps you intend to rerun. For live NVIDIA summarization, copy [.env.example](.env.example) to `.env`, enter your own `NVIDIA_API_KEY`, then run `.\tools\load-env.ps1 -Path .env` in the same shell.

## Run the stages

Stages 01–06 below use the supplied baseline corpus. Stage 07's default command replays the combined assessment corpus from four saved partitions. To process the summaries just produced by stages 01–06 instead, use the stage 07 command immediately below the table. Stages 08–10 consume the resulting assignments in either case.

| Stage guide | Command from repository root | Saved results |
|---|---|---|
| [01 · Import the source CSV](01_collect/README.md) | `python 01_collect/run/import_dataset.py` | [Notebook](01_collect/01_collect.ipynb) |
| [02 · Filter English and group stories](02_clean/README.md) | `python 02_clean/run/run.py` | [Notebook](02_clean/02_clean.ipynb) |
| [03 · Generate and validate summaries](03_nvidia_summarization/README.md) | `python 03_nvidia_summarization/run/summarize_articles.py --run` | [Notebook](03_nvidia_summarization/03_nvidia_summarization.ipynb) |
| [04 · Publish Parquet and CSV](04_publish_summaries/README.md) | `python 04_publish_summaries/run/publish.py --export-csv` | [Notebook](04_publish_summaries/04_publish_summaries.ipynb) |
| [05 · Explore retention, sources and summaries](05_explore_data/README.md) | `python -m jupyter nbconvert --execute --ExecutePreprocessor.timeout=-1 --to notebook --inplace 05_explore_data/05_explore_data.ipynb` | [Notebook](05_explore_data/05_explore_data.ipynb) |
| [06 · Embed summaries with MiniLM and BGE](06_embed_summaries/README.md) | `python 06_embed_summaries/run/run.py` | [Notebook](06_embed_summaries/06_embed_summaries.ipynb) |
| [07 · Publish the six cluster IDs](07_fit_clusters/README.md) | `python 07_fit_clusters/run/main.py` | [Notebook](07_fit_clusters/07_fit_clusters.ipynb) |
| [08 · Publish category names and counts](08_name_clusters/README.md) | `python 08_name_clusters/run/name_clusters.py` | [Notebook](08_name_clusters/08_name_clusters.ipynb) |
| [09 · Create the grouped split and Colab inputs](09_split_dataset/README.md) | `python 09_split_dataset/run/build_splits.py` | [Notebook](09_split_dataset/09_split_dataset.ipynb) |
| [10 · Train locally with the six-class profile](10_train_classifier/README.md) | `python -u 10_train_classifier/run/train.py --config 10_train_classifier/run/train_config.json` | [Notebook](10_train_classifier/10_train_classifier.ipynb) |

**Use the stage 06 corpus.** Restore the frozen teacher and encoder assets, or fit them using the labeled baseline as described in the [stage 07 guide](07_fit_clusters/README.md). To label the published summary CSV:

```powershell
python 07_fit_clusters/run/main.py --input 04_publish_summaries/run/summarized_data.csv
```

**Replay the selected training experiment.** Restore `train.csv`, `val_original.csv`, `val_fresh.csv` and `test.csv` under `09_split_dataset/run/additional_100k/real_through_batch_0005/`. Run stages 07–09 with their default commands. Stage 09 writes the input ZIP for the [Colab training notebook](cloud/six_class_training/six_class_training.ipynb). That notebook contains the training procedure used for the reported result. The local profile uses smaller batches for local hardware.

## Use the selected model

Restore `best_six_class_model.pt` and its `tokenizer/` directory from the results archive to `10_train_classifier/run/artifacts/six_class/`. The first inference also needs the RoBERTa architecture config, available from the model cache or Hugging Face. With the stage 09 test split restored, the second command recomputes the held-out report.

```powershell
python 10_train_classifier/run/predict.py --summary "The striker scored twice in the league final."
python 10_train_classifier/run/evaluate.py
```

## Additional collection

For a live English crawl, install the scraper in the project environment once:

```powershell
git clone https://github.com/mmyahya29/supescrapper.git 01_collect/run/supescrapper
git -C 01_collect/run/supescrapper checkout 71579d2e950178c891b8cad187c0fc8977d7b6a7
git -C 01_collect/run/supescrapper apply ../english_filter.patch
python -m pip install -e "./01_collect/run/supescrapper[ui,async,impersonate]"
```

With NVIDIA access and the frozen teacher assets restored, run `python 01_collect/run/additional_100k/fresh_crawl.py`. It targets 100,000 new accepted articles and pools the five batches before creating a six-category split. Its default stopping point is stage 09. To replay the historical 98,582 accepted rows, restore the batches listed in the [snapshot manifest](01_collect/run/additional_100k/accepted_snapshot.json) and run `python 01_collect/run/additional_100k/reproduce_snapshot.py`.
