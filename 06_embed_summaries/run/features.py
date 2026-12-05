"""Create reproducible summary-only semantic features for clustering."""
from datetime import datetime, timezone
import argparse
import hashlib
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_nvidia_summarization/run"))
from summarize_articles import summary_sentences
INPUT = ROOT / "04_publish_summaries/run/summarized.parquet"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME, help="SentenceTransformer model ID")
    parser.add_argument("--input", type=Path, default=INPUT, help="Summarized article Parquet")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "06_embed_summaries/run/vectors",
                        help="Output folder; separate folders preserve embedding candidates")
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "processed_data.csv"
    matrix_path = output_dir / "embeddings.npy"
    index_path = output_dir / "embedding_index.csv"
    summary_path = output_dir / "feature_summary.json"
    figure_path = output_dir / "feature_overview.png"
    input_path = args.input.resolve()
    frame = pd.read_parquet(input_path, columns=["article_id", "title", "summary", "source_domain", "split",
                                           "story_group_id", "ai_reference_category"])
    sentence_counts = frame["summary"].fillna("").astype(str).map(
        lambda text: len(summary_sentences(text)) if text.strip() else 0)
    invalid_summaries = ~sentence_counts.isin([4, 5])
    if invalid_summaries.any():
        raise ValueError(f"Feature engineering requires valid 4-5 sentence summaries; "
                         f"{int(invalid_summaries.sum())}/{len(frame)} rows are missing or invalid")
    torch.set_num_threads(16)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    model = SentenceTransformer(args.model, device="cpu")
    model_limit = int(model.max_seq_length)
    model.tokenizer.model_max_length = 1_000_000
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.max_seq_length = model_limit
    matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype="float32", shape=(len(frame), model.get_embedding_dimension()))
    texts = frame["summary"].astype(str).tolist()
    started = time.monotonic()
    for start in range(0, len(texts), BATCH_SIZE):
        matrix[start:start + BATCH_SIZE] = model.encode(
            texts[start:start + BATCH_SIZE], batch_size=BATCH_SIZE, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")
        done = min(start + BATCH_SIZE, len(texts))
        if done == len(texts) or done % (BATCH_SIZE * 20) == 0:
            elapsed = time.monotonic() - started
            rate = done / max(elapsed, 1e-6)
            remaining = (len(texts) - done) / max(rate, 1e-6)
            print(f"summary embeddings {done:,}/{len(texts):,} | {rate:.1f} rows/s | "
                  f"ETA {remaining/60:.1f} min", flush=True)
    matrix.flush()
    metadata = frame.copy()
    metadata.insert(0, "embedding_row", np.arange(len(frame), dtype="int64"))
    metadata.to_csv(output, index=False)
    frame[["article_id"]].assign(embedding_row=np.arange(len(frame), dtype="int64"))[['embedding_row', 'article_id']].to_csv(index_path, index=False)
    rng = np.random.default_rng(20261127)
    selected = rng.choice(len(frame), min(5000, len(frame)), replace=False)
    projection = PCA(n_components=2, random_state=20261127).fit_transform(np.asarray(matrix[selected]))
    fig, ax = plt.subplots(figsize=(11, 7))
    selected_frame = frame.iloc[selected]
    for split, color in (("train", "#2d527d"), ("validation", "#14685f"), ("test", "#684569")):
        mask = selected_frame["split"].to_numpy() == split
        ax.scatter(projection[mask, 0], projection[mask, 1], s=5, alpha=.28, label=split, color=color)
    ax.set_title("Summary-only semantic embeddings by reserved split")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(), "method": "sentence-transformers",
        "model": args.model, "dimension": int(matrix.shape[1]), "rows": len(frame),
        "features": ["summary"], "metadata_only": ["ai_reference_category", "title", "source_domain", "split", "story_group_id"],
        "batch_size": BATCH_SIZE,
        "cpu_dynamic_quantization": True, "input_sha256": sha256(input_path),
        "matrix_sha256": sha256(matrix_path), "csv_sha256": sha256(output),
        "index_sha256": sha256(index_path), "split_counts": frame["split"].value_counts().to_dict(),
    }
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
