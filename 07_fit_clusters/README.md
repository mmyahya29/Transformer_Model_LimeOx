# 07 · Fit or apply the ten-category model

[Open the executed notebook](07_fit_clusters.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input for fitting** · Both stage 06 matrices, their IDs, the baseline story partitions and AI reference categories. The fit compares candidate representations and learns one prototype per category.

```powershell
python 07_fit_clusters/run/main.py
```

**Output** · `07_fit_clusters/run/category_prototypes/model.pt`, its `encoders/`, assignment audit, fit metrics and `07_fit_clusters/run/cluster_ids.csv`.

**Apply to new summaries** · Restore the fitted stage 07 model and its encoder directory. Give the predictor a CSV with a `summary` column. It preserves the input columns and appends `cluster`, `category`, `score` and `passes_threshold`.

```powershell
python 07_fit_clusters/run/category_prototypes/predict.py --input summaries.csv --output labeled.csv
```
