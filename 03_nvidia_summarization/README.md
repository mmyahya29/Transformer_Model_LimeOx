# 03 · Summarize with NVIDIA NIM

[Open the executed notebook](03_nvidia_summarization.ipynb) · [Repository setup](../README.md)

Run the commands below from the repository root after activating the environment.

**Input** · Stage 02 clean Parquet, `NVIDIA_API_KEY` and `03_nvidia_summarization/run/summarization_config.json`. The summarizer sends the title and body and validates each summary. Rerun the same command to resume from the ledger.

```powershell
python 03_nvidia_summarization/run/summarize_articles.py --run
```

**Output** · `03_nvidia_summarization/run/summaries_new_corpus.sqlite3` stores responses. `clean_with_summaries.parquet` in the same directory joins them to articles. For an exact historical replay, restore the original ledger and join its model responses:

```powershell
python 03_nvidia_summarization/run/summarize_articles.py --join-only --merge-models nvidia/nemotron-3.5-bolt-e4b mistralai/mistral-large-4-1t-a52b
```
