> For the current ten-stage assessment, use the [notebook index and run guides](README.md). This document records the original project plan.

# News article processing, clustering and classification

Build a classifier that takes an article's generated summary and returns a news category, its ID and a probability. The project specification is the supplied *End-to-End News Article Processing, Clustering, and Classification Pipeline* PRD, especially §§3–5 and 7–9. This plan maps the pipeline stages to the required submission tree. [Workflow diagram](news-workflow.png)

## Numbered pipeline folders

| Step folder | Input | Main outputs in run/ | Responsibility |
|---|---|---|---|
| 01_collect | Supplied article CSV | input/scrapped_data.csv | Collection is the replay starting point; the canonical corpus views are under 01_collect/data/. |
| 02_clean | Collection CSV | clean.parquet, rejected.parquet, manifest and visual EDA (CSV mirror optional) | Reserve train, validation and test membership by story group. |
| 03_nvidia_summarization | Clean title and body | clean_with_summaries.parquet and NVIDIA response ledger | Preserve 4–5 sentence summaries, model and prompt provenance. |
| 04_publish_summaries | Clean records and NVIDIA checkpoint | summarized.parquet and publication.json (CSV is opt-in) | Compare original fields and ID order, then validate every summary before publication. |
| 05_explore_data | Published corpus and cleaning audit | explore.ipynb and plots/ | Inspect source, language, category, time and length distributions. |
| 06_embed_summaries | Published summaries | vectors/ with MiniLM and BGE matrices, indexes and manifests | Encode only summary text. |
| 07_fit_clusters | Summary embeddings, reserved partitions and training AI categories | cluster_ids.csv, fit_summary.json and category_prototypes/model.pt | Learn ten supervised prototypes and select the encoder and epoch on validation. |
| 08_name_clusters | Frozen prototype assignments and checkpoint | cluster_names.csv, article_assignments.csv, category_metrics.csv and article_explorer.html | Finalize cluster IDs and names for all articles and measure agreement with AI references. |
| 09_split_dataset | Finalized cluster assignments and summaries | train.csv, val.csv, test.csv and split_summary.json | Exclude article-level AI labels. Stratify every final category across train, validation and test while preserving disjoint story groups. |
| 10_train_classifier | Step 09 train and validation CSVs | `artifacts/weighted_sqrt/` with epoch-3 checkpoint, tokenizer, run config, logs, histories, plots and per-class metrics | Reproduce the summary-only RoBERTa encoder and dense head. Preserve the epoch-3 checkpoint selected by validation macro-F1. |
| 11_evaluate_report | One final continuation checkpoint plus held-out test partitions from every 20K batch | `run/<run-name>/final_test_metrics.json`, per-class CSV, confusion matrices, predictions and visual report from `stage.ipynb` | Evaluate the final model once after all batches; report overall and class-wise accuracy/precision/recall/F1/support against frozen-cluster targets. |

The root reproduction notebook runs steps 01–09 with the project Python kernel. Its REBUILD switch selects saved-output review or full regeneration. Step 10 has a separate saved-output notebook and configurable trainer. The selected checkpoint and metrics are reproducible from the pinned Step 09 splits, saved model and tokenizer, and training configuration. Step 11 evaluates the final continuation model on all reserved batch test partitions once and saves detailed class-wise metrics and plots. The `cloud/` experiment files and temporary learning-rate/distillation trials were removed. The retained Stage 10 result is the original epoch-3 checkpoint.

## Additional English corpus continuation

The new Supescrapper version is pinned by the collection ledger and source list. Its live pipeline uses Lingua 2.2.0 on each fetched headline plus the first 1,200 body characters. English rows count toward the additional-corpus target and publish in a separate accepted CSV. Non-English or uncertain rows are written to a separate rejected CSV. The source list combines the original domains with the package's maintained source list (503 unique entries; 493 normalized publishers). The original collection export is preserved. `reproduce_fresh_100k_batches.ipynb` starts a fresh 100,000-row English-only scrape in isolated timestamped storage, exports five immutable batches, and runs every batch through cleaning, NVIDIA summarization, EDA, summary-only BGE embeddings, frozen Stage 07 category assignment, and category-wise story-group splits. The default final step combines the original and additional articles, preserves the evaluation partitions, and balances the training classes using real articles first and alternate summaries for remaining deficits. The master notebook stops after Stage 09. A later explicit training run can continue the retained epoch-3 checkpoint.

## Replacement corpus run (current source of truth)

The current baseline replaces the historical 57,085-article capture, which is archived under `legacy/`. The user-supplied `01_collect/run/source/labeled.accepted.csv` is the corpus source; it has 115,227 article rows across 351 publisher domains, valid URL/title/body fields, no duplicate article URLs, and no missing titles, bodies or URLs. `01_collect/run/import_dataset.py` normalizes it into `01_collect/run/input/scrapped_data.csv` to preserve the collection-stage interface; this is a replay/import, not a claim that the articles were fetched anew. The source contains NVIDIA Nemotron (`nvidia/nemotron-3.5-bolt-e4b`) reference labels. These are renamed `ai_reference_category` and used as supervised category targets in stage 07 and references for evaluation.

Lingua 2.2.0 detects English from title plus the first 1,200 body characters. The current audit retains 68,236/115,227 English records (59.2%); 46,991 other-language or unknown records are excluded. Cleaning keeps 61,676 and rejects 6,560 (4,405 near-duplicate stories, 687 exact-body duplicates, 1,466 single-paragraph records, 1 short title and 1 canonical duplicate URL). Step 09 now creates a deterministic, label-stratified 80/10/10 split of the 61,676 finalized cluster labels, producing 49,343 train / 6,167 validation / 6,166 test rows. The supplier had one duplicate article ID for a BBC story whose URL differed only by tracking parameters; URL normalization collapses it and the clean output has unique IDs and URLs. All derived stages are regenerated from these English clean rows. Old embeddings and cluster results are invalid for this corpus and must not be reused.

Each NVIDIA summary supplies the input to both encoders. The AI categories supervise prototype learning on training rows. Validation selects the representation, epoch and review thresholds. A frozen model assigns the nearest category center to each article. Step 08 publishes that assignment as the final label.

## What changed and why

| Area | Earlier plan | Revised decision |
|---|---|---|
| Collection and cleaning | CSV → Parquet | Keep the reproducible working stages in numbered `run/` folders and canonical source snapshots under `01_collect/data/`. Collection is CSV; cleaning publishes Parquet by default, with CSV mirrors only when explicitly requested. CSV article bodies contain quoted paragraph newlines and must be read with a CSV-aware parser. |
| Summaries | Optional enrichment in cleaning | Make successful summarization a prerequisite for features, cluster review and prediction. Prompt v3 returns exactly four or five sentences; valid five-sentence v2 cache records remain reusable with their provenance recorded. |
| Representation | Fuse headline with chunks of full body | Cluster on the summary-only sentence embedding. The selected BGE-small candidate is compared with MiniLM; title and article metadata remain available for inspection but do not enter clustering. |
| Clusters and names | Unsupervised density clusters with post-fit name matching | Fit ten supervised prototypes on training summaries and finalize each nearest-center category. |
| Classifier | RoBERTa and a custom dense head on title/body | Retain the custom architecture and use summary text only. Publish a prediction interface and reloadable best checkpoint. |
| Assessment and delivery | Numbered working folders, ZIP handoffs and a strict accuracy gate | Use the prescribed folders, CSV/JSON artifacts, logs, PDF report and one final ZIP. Above 90% held-out accuracy remains the project goal. Report the measured result at any score. |

## Submission layout and current state

The selected BGE prototype model assigns all 61,676 summaries. On 6,214 test articles, agreement with AI categories is 80.88% and macro F1 is 0.732. The stage 07 model augments BGE with category votes from the nearest training summaries. Step 09 includes every assignment. Validation-calibrated confidence thresholds serve as a review aid.

Use the numbered stage table above for current runtime paths. Each step consumes the previous numbered handoff directly.

## Implementation sequence and acceptance checks

### 1. Collect and export

For a true future scrape, read `01_collect/run/sources.yaml`, resume the capture ledger, respect per-host throttling, robots and retry rules, and retain verified permalinks. For this replacement run, replay the supplied accepted-article corpus using `01_collect/run/import_dataset.py`; export all 115,227 records to UTF-8 CSV with stable IDs, real URLs, source domains, titles, descriptions and bodies. Preserve the incoming NVIDIA category as `ai_reference_category` and record its model provenance. This is an import/replay, not a claim that the articles were newly fetched.

Keep the normalized current CSV at `01_collect/run/input/scrapped_data.csv`. The CSV keeps the actual article URL and publisher host as separate fields and retains nullable description, author and publication timestamp. Validate multiline CSV records, stable IDs, URL uniqueness, per-source counts and required-field missingness. The collection report records import provenance and hashes. True scrape/replay instructions remain in [the collection README](01_collect/README.md).

### 2. Clean and validate

Detect language reproducibly with pinned Lingua 2.2.0 using title and the first 1,200 body characters. Keep `incoming_language_audit.csv` with detected language and provenance; filter `detected_language == en` into the English handoff before cleaning. Run URL/text normalization, publisher-tail cleanup, validation, exact duplicate and conservative syndicated-story checks. Retain AI reference labels only as metadata. Export clean Parquet by default, plus a manifest with source hashes, language counts, accepted/rejected counts, reject reasons, publisher counts and story-group split membership. A full clean CSV mirror is opt-in. The current clean snapshot retains 61,676 of 68,236 English records.

### 3. Summarize with the NVIDIA API

Run `03_nvidia_summarization/run/summarize_articles.py` against `02_clean/run/clean.parquet`, passing each article's title and body without category labels. Keep the API credential process-only. Summarize long articles in passages and combine the results. Version prompts and preserve successful responses in the SQLite ledger so reruns resume safely. Track successes, pending/invalid rows, retries, model, prompt text/config hashes and per-row prompt version.

The deadline run uses NVIDIA's OpenAI-compatible chat completions endpoint and a process-only credential. A corpus-specific SQLite ledger makes the run resumable. The previously cached model outputs remain preserved; still-uncovered rows are assigned to `nvidia/nemotron-3.5-lightning-30b-a3b`. The single worker uses `--no-publish`; the shared summary output is merged once after full validation. The run is configured for 20 RPM, up to 64 concurrent calls, batches of up to 64 articles/200,000 input characters, and bounded exponential retries for HTTP 429s, status errors and streamed API failures. Prompt v6 requires exactly four concise sentences of at most 15 words each, one output per article index, faithful attribution, uncertainty, names and dates, and no splitting article roundups. Lightning uses the OpenAI SDK, `temperature=0.2`, `top_p=0.95`, direct-answer mode (`enable_thinking=false`), `max_tokens=8,192`, and a strict JSON schema requiring one result per article and 4–5 sentences per result. The parser adds terminal punctuation when a sentence string lacks it; it does not rewrite sentence content. The larger output budget aims to reduce rejected/truncated rows across 64-item requests. A 140,000-character per-article limit avoids serial passage calls on this corpus (maximum observed body: 133,831 characters); old 12,000-character v3/v4 ledger keys, 8,192/32,768-token v5 keys and 4,096/6,144-token v6 keys remain reusable. Direct-answer JSON-schema canaries passed; malformed/incomplete results remain pending. Checkpoint groups are capped at 2,048 rows to keep ledger progress incremental. Do not use extractive fallbacks; failed or invalid rows are retried from the ledger before requiring full coverage for embeddings. Audit summary validity/readability, entities, dates, attribution, event coverage, repetition and unsupported claims on a source-stratified sample.

### 4. Publish clean and summarized editions

Keep separate raw, clean and summarized snapshots. Publish 04_publish_summaries/run/summarized.parquet with the clean article fields plus summary, joined by stable article ID. A CSV mirror is optional and is generated only on request. Compare IDs, row order and original fields against the clean input. Retain pending and failed rows in the audit and report their counts. Admit only validated, nonempty title/summary pairs to feature engineering. Record the coverage denominator at each handoff so downstream exclusions are visible.

### 5. Explore the cleaned, summarized dataset before embeddings

Run `05_explore_data/run/explore.ipynb` after summary validation and before feature generation. Visualize English retention, publisher concentration, AI reference-label imbalance, body and summary lengths, 4–5 sentence coverage, publication-time coverage, and category/source mix. Check URL uniqueness, missing fields, summary coverage, prompt-version provenance and split integrity. These plots support data review only; reference labels do not change text features or clustering.

### 6. Engineer summary-only semantic features

Generate frozen Sentence Transformers embeddings from the summary text only; do not embed titles or use TF-IDF. MiniLM is the baseline; BGE-small (`BAAI/bge-small-en-v1.5`) is the active candidate after baseline coherence fell short. Keep candidates in separate output folders. Record model, tokenizer limits, batch size, quantization, input/output hashes, split counts and article/vector index. Require finite vectors and one-to-one row alignment. The feature notebook compares active and baseline artifacts and displays the PCA diagnostic. After clustering, the interactive map colors all 61,676 articles by cluster and hover shows the summary, AI reference, assigned category, cluster ID, partition and confidence.

### 7. Fit ten clusters on summary embeddings

Run 07_fit_clusters/run/main.py to learn ten category centers from training summaries and AI targets. Compare MiniLM, BGE and their concatenation by validation macro F1. Save the checkpoint, article assignments, semantic evidence, test metrics and a two-dimensional projection of all articles.

### 8. Name and review all ten clusters

Run 08_name_clusters/run/name_clusters.py. Read the frozen checkpoint category order, verify all numeric assignments and publish article_id, split, label_id and label. Review class counts, held-out confusion and per-category metrics in ten_cluster_visualization.ipynb.

### 9. Prepare train, validation and test splits

Build 09_split_dataset/run/train.csv, val.csv and test.csv from the final ten-cluster assignments. Assign story groups within each final label using deterministic 80% train, 10% validation and 10% test ratios. The model target is the final prototype ID label_id, with label as its display name. Drop article-level ai_reference_category and every other AI-label field from all model split files. Keep article_id, summary, label, label_id and story_group_id. Verify unique IDs, disjoint story groups, exact row counts and class counts. The current run assigns every article, so there are no clustering-noise exclusions. The cluster labels are automatically generated pseudo-labels, not human-verified truth. Balance only training data after the split, using train-only sampling or class weights.

### 10. Train the classifier (planned)

Fine-tune pretrained English RoBERTa-base on summary text only, with the custom dense head. Reserve special tokens within 512 positions, mean-pool the summary span, then use Linear(768,256), LayerNorm, GELU, dropout 0.30 and a final linear category layer. Begin with AdamW, encoder/head rates 2e-5 / 1e-4, effective batch 32, 10% warmup, gradient clipping 1.0 and up to five epochs. Record hardware, accumulation, precision and random seeds. Log training/validation loss, accuracy and macro F1 each epoch. Save numbered checkpoints and select best_model.pt by validation macro F1, breaking ties by accuracy, with patience of two epochs. Bundle tokenizer, label map and architecture settings. Verify reload and demonstrate a single summary prediction returning category name, ID and softmax probability.

### 11. Evaluate and report (planned)

Evaluate against the held-out cluster-derived pseudo-labels, and report that this measures imitation of the cluster assignments. Use validation to diagnose underfitting, overfitting, rare-class recall, publisher bias and confused categories. Trace errors back to source quality, summary omissions, feature choices or ambiguous cluster labels. Record each experiment’s hypothesis, changed parameter, parent run, validation result and decision. Freeze the selected candidate, run the independent test once, and report accuracy, per-class precision/recall/F1 and support, macro/weighted averages, and raw and row-normalized confusion matrices. Inspect misclassified summaries and compare classifier predictions with the fixed cluster IDs. Do not interpret these scores as agreement with human category truth. Report coverage and a story-group bootstrap interval for accuracy. For a later revision informed by test errors, obtain a fresh holdout.

Publish train.log, test.log, test_report.txt, checkpoints and best_model.pt under 11_evaluate_report/run/. The final PDF covers objectives, problem, methods at every stage, results, charts and cluster visualizations, error analysis, challenges, improvements, limitations and future work. A presentation is optional. The root README must cover installation, stage commands, configurable paths, API environment variables, training, evaluation and inference. Build one ZIP with the complete root folder and intermediate datasets. Exclude credentials, secret-bearing logs and the virtual environment. Verify filenames against §7, dataset hashes, row joins, config resolution and a clean-environment model reload.

## Grading evidence

| PRD component | Weight | Evidence to retain |
|---|---:|---|
| Collection / cleaning / summarization / features | 10% each | Source and missing-field counts, duplicate and cleaning audit, factual summary review, representation comparison |
| Clustering / cluster labeling | 15% / 10% | Learned prototype centers, validation selection, per-category held-out agreement, finalized labels and interactive summary review |
| Classification | 20% | Split audit, best checkpoint, learning curves, per-class test report and errors |
| Organization / submission / reproducibility | 5% each | Module configs and README, exact deliverable inventory, replay evidence and experiment history |
