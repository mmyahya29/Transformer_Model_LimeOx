# 06 · Embed the summaries

[Open the executed notebook](06_embed_summaries.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Stage 04 published Parquet. Run both encoders for the stage 07 model comparison. Only the summary enters the encoder. The encoder files must be available locally or downloadable on first use.

```powershell
python 06_embed_summaries/run/run.py
```

**Output** · MiniLM files under `06_embed_summaries/run/vectors/` and BGE files under its `candidates/bge-small-en-v1.5/` directory. Each contains `embeddings.npy`, `embedding_index.csv`, `processed_data.csv` and `feature_summary.json`. Keep each index with its matrix.
