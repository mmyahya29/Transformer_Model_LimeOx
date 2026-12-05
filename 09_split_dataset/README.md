# 09 · Split by category and story group

[Open the executed notebook](09_split_dataset.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Stage 08 assignments and stage 06 BGE `processed_data.csv`. Allocate each category approximately 80/10/10, keeping each story group in one partition. Balance only the training partition when building a continuation.

```powershell
python 09_split_dataset/run/build_splits.py
```

**Output** · `09_split_dataset/run/train.csv`, `val.csv` and `test.csv` with article ID, story group, summary, label and label ID. Inspect class support in `09_split_dataset/09_split_dataset.ipynb`.
