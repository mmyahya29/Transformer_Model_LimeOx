# Implementation plan

The pipeline has ten stages. The [stage index](README.md#run-the-stages) lists each module, its command and its executed assessment notebook. The [project summary](summary.md) records the original ten-category design, additional collection and final six-category decision.

1. Import accepted articles with stable identifiers, URLs, domains, titles and bodies, or collect a new English corpus.
2. Detect English, normalize article content, remove duplicates and assign story groups.
3. Generate four- or five-sentence NVIDIA summaries and keep a resumable response ledger.
4. Validate row identity, provenance and summary length before publishing the canonical Parquet and optional CSV.
5. Inspect corpus coverage, category mix and summary lengths.
6. Encode summaries with MiniLM and BGE for the prototype experiments.
7. Fit or restore the supervised prototype teacher, then map its winning fine category to one of six public IDs.
8. Publish the six category names, article assignments and class counts. Measure teacher agreement on the historical AI reference when available.
9. Make a fresh grouped, category-stratified 70/15/15 split and package it for training. The assessment split uses 117,802 real summaries.
10. Fine-tune the summary-only RoBERTa encoder and dense six-output head. Select the Colab checkpoint on validation macro-F1 and report held-out accuracy, class precision, recall, F1 and confusion counts. Preserve the three ten-class trials for comparison.
