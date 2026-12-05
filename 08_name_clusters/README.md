# 08 · Publish cluster names and final labels

[Open the executed notebook](08_name_clusters.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Stage 07 numeric assignments, fitted category map and assignment audit. Use the model’s ordered category names as the targets for the transformer.

```powershell
python 08_name_clusters/run/name_clusters.py
```

**Output** · `08_name_clusters/run/article_assignments.csv`, `cluster_names.csv` and `category_metrics.csv`. Inspect assignments in `08_name_clusters/08_name_clusters.ipynb`.
