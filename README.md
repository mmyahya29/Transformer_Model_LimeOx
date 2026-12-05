# News article categorization

Run stages 01â€“10 in order to rebuild the baseline from articles with reference categories. To classify an English summary with the retained RoBERTa model, use the [Stage 10 prediction example](10_train_classifier/README.md#stage-10--predict-with-the-retained-epoch-3-model). To process new, unlabeled scrapes with the frozen category model, use the **additional corpus** route below. [Experiment history and results](summary.md)

## Assessment walkthrough

Open a notebook link to read its saved tables, plots and results directly on GitHub. Each stage has one notebook and one guide at the folder root. Its implementation lives under `run/`. Stage 10 includes the held-out evaluation. To refresh reports locally, restore the corresponding inputs and run the notebook with the project Python kernel.

| Stage | Assessment notebook | Reproduce |
|---|---|---|
| 01 Â· Collect or import articles | [View saved results](01_collect/01_collect.ipynb) | [Inputs, outputs and commands](01_collect/README.md) |
| 02 Â· Clean and group English articles | [View saved results](02_clean/02_clean.ipynb) | [Inputs, outputs and commands](02_clean/README.md) |
| 03 Â· Summarize with NVIDIA NIM | [View saved results](03_nvidia_summarization/03_nvidia_summarization.ipynb) | [Inputs, outputs and commands](03_nvidia_summarization/README.md) |
| 04 Â· Publish the summaries | [View saved results](04_publish_summaries/04_publish_summaries.ipynb) | [Inputs, outputs and commands](04_publish_summaries/README.md) |
| 05 Â· Explore the corpus | [View saved results](05_explore_data/05_explore_data.ipynb) | [Inputs, outputs and commands](05_explore_data/README.md) |
| 06 Â· Embed the summaries | [View saved results](06_embed_summaries/06_embed_summaries.ipynb) | [Inputs, outputs and commands](06_embed_summaries/README.md) |
| 07 Â· Fit or apply the ten-category model | [View saved results](07_fit_clusters/07_fit_clusters.ipynb) | [Inputs, outputs and commands](07_fit_clusters/README.md) |
| 08 Â· Publish cluster names and final labels | [View saved results](08_name_clusters/08_name_clusters.ipynb) | [Inputs, outputs and commands](08_name_clusters/README.md) |
| 09 Â· Split by category and story group | [View saved results](09_split_dataset/09_split_dataset.ipynb) | [Inputs, outputs and commands](09_split_dataset/README.md) |
| 10 Â· Train the classifier | [View saved results](10_train_classifier/10_train_classifier.ipynb) | [Inputs, outputs and commands](10_train_classifier/README.md) |

## Setup

Run these commands in PowerShell from the repository root. The pinned environment is Python 3.12 on Windows.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For live collection, install the pinned scraper and apply the English filter once on a new checkout.

```powershell
git clone https://github.com/mmyahya29/supescrapper.git 01_collect/run/supescrapper
git -C 01_collect/run/supescrapper checkout 71579d2e950178c891b8cad187c0fc8977d7b6a7
git -C 01_collect/run/supescrapper apply ../english_filter.patch
python -m pip install -e "./01_collect/run/supescrapper[ui,async,impersonate]"
```

The root `requirements.txt` installs the pinned pipeline and scraper dependencies. The editable install above adds the patched collection command. Articles and trained weights are supplied separately. For an assessment using the retained classifier, install the dependencies, restore the checkpoint and tokenizer, and use the Stage 10 prediction example. Only live NVIDIA summarization needs a key.

### Configure your environment

From the repository root, create your private file once, enter your own values in the editor, then load it before starting Python or Jupyter. Run the last command again when you open a new terminal. Empty values and comments are skipped.

```powershell
Copy-Item .env.example .env
notepad .env
.\tools\load-env.ps1 -Path .env
```

The [root template](.env.example) covers `NVIDIA_API_KEY` and optional batch selectors. Stage-specific templates are available for [collection](01_collect/.env.example), [summarization](03_nvidia_summarization/.env.example), [splitting](09_split_dataset/.env.example), [training and evaluation](10_train_classifier/.env.example) and [cloud runs](cloud/.env.example). To use one, copy it to `.env` in the same folder and pass that fileâ€™s path to `load-env.ps1`. Stage 03 also supports a [single-line key file](03_nvidia_summarization/NVIDIA_API.env.example): copy it to `03_nvidia_summarization/NVIDIA_API.env` and replace its entire contents with your key. The summarizer reads that fallback directly. Git excludes populated environment files and both `.venv/` and `venv/`.

## Additional corpus Â· Fresh scrape or replay

- **Fresh crawl** Â· Restore the baseline inputs and fitted stage 07 assets, configure NVIDIA access, then run `python 01_collect/run/additional_100k/fresh_crawl.py`. The master uses the checked-in publisher list, targets 100,000 accepted English articles, exports five batches, and processes them through splitting and training-only balancing. Keep the default `STOP_BEFORE_TRAINING=True` to inspect those outputs first. New live crawls and new NIM calls can produce different content.
- **Historical snapshot** Â· Restore the five accepted CSVs listed in `01_collect/run/additional_100k/accepted_snapshot.json`. Run `python 01_collect/run/additional_100k/reproduce_snapshot.py` to verify and rebuild the 98,582-row export. To process those rows with the frozen teacher, use `python 01_collect/run/additional_100k/process_batch.py` in batch ID order with `NEWS_BATCH_ID=batch_0001` through `batch_0005` set in the launching environment. Each batch writes stage outputs under `run/additional_100k/<batch_id>/`.
- **Real-article continuation** Â· After all five historical batch splits exist, run the commands below. They publish combined files, select eligible real articles, keep the original validation set for comparison and initialize training from the separately restored epoch-3 weights. The continuation writes to `10_train_classifier/run/artifacts/real_article_ce_epoch3/`.

```powershell
python 09_split_dataset/run/additional_100k/consolidate_batches.py
python 09_split_dataset/run/prepare_real_continuation.py
python -u 10_train_classifier/run/train.py --config 10_train_classifier/run/real_article_ce_epoch3.json
```
