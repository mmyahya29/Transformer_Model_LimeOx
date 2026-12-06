# 08 · Publish the six final labels

Run `python 08_name_clusters/run/name_clusters.py` from the project root. It reads Stage 07’s `run/six_class/cluster_ids.csv`, verifies each integer against the fixed category order, and publishes `run/six_class/article_assignments.csv` and `cluster_names.csv`. The article ID, story group, summary and fine source label travel with the published target. Stage 10 uses only the summary as input.

The names describe the merged sections directly. Keeping the fine label makes it possible to ask whether an error in `health_other` originated in health coverage or in an already ambiguous “other” story. No per-article AI inference is needed to name a new summary. For the historical teacher audit, restore `07_fit_clusters/run/category_prototypes/article_assignments.csv`. Its held-out AI references are mapped to the same six names for the separate `teacher_test_report.json` report. The teacher benchmark covers 6,214 articles; the active assignment file covers 117,802.

[Assignment counts and interactive summary map](08_name_clusters.ipynb)

[Stage findings](summary.md)

The map cell writes its interactive summary tooltips to the ignored local file `run/six_class/private_summary_explorer.html`. The committed notebook displays the static cluster plot.
