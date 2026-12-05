# 05 · Explore the corpus

[Open the executed notebook](05_explore_data.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Collection, language audit, clean articles and published summaries. Inspect publisher coverage, retention, text lengths and category counts.

```powershell
python -m jupyter nbconvert --execute --ExecutePreprocessor.timeout=-1 --to notebook --inplace 05_explore_data/05_explore_data.ipynb
```

**Output** · Tables and figures in the executed notebook and its plots directory. Stage 06 reads the published articles directly.
