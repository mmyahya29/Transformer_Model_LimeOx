"""Classify English article summaries with a selected Stage 10 checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from train import RobertaSummaryClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent /
                        "artifacts/six_class/best_six_class_model.pt")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary", action="append", help="Repeat for multiple summaries.")
    source.add_argument("--parquet", type=Path, help="Stage 03/04 file containing article_id and summary.")
    parser.add_argument("--encoder-config", help="Optional local RoBERTa config directory for offline use.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(not summary.strip() for summary in args.summary or []):
        parser.error("Each --summary needs article text.")
    if not args.checkpoint.is_file():
        parser.error(f"Restore the selected best_model.pt and its sibling tokenizer/ in {args.checkpoint.parent}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("input_mode", "summary") != "summary":
        parser.error("This command requires a summary-only checkpoint.")
    names = checkpoint.get("labels") or checkpoint["class_names"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint.parent / "tokenizer", local_files_only=True)
    encoder_config = AutoConfig.from_pretrained(args.encoder_config or checkpoint["model_name"])
    # The retained epoch-3 format predates the dropout field. Dropout is disabled in eval mode.
    model = RobertaSummaryClassifier(checkpoint["model_name"], len(names), checkpoint.get("dropout", 0.3), False,
                                     checkpoint.get("head_width", 256), encoder_config=encoder_config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device).eval()
    del checkpoint["model_state"]

    def batches():
        if args.parquet:
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=8, columns=["article_id", "summary"]):
                yield batch.to_pydict()
        else:
            for start in range(0, len(args.summary), 8):
                yield {"summary": args.summary[start:start + 8]}

    with torch.inference_mode():
        for rows in batches():
            if any(not isinstance(s, str) or not s.strip() for s in rows["summary"]):
                raise ValueError("An article has no summary. Complete stage 03 before inference.")
            tokens = tokenizer(rows["summary"], padding=True, truncation=True, max_length=checkpoint.get("max_length", 256),
                               return_special_tokens_mask=True, return_tensors="pt").to(args.device)
            scores = model(tokens.input_ids, tokens.attention_mask, tokens.special_tokens_mask).softmax(1)
            for i, row in enumerate(scores.cpu()):
                index = int(row.argmax())
                result = {"label_id": index, "category": names[index], "score": round(row[index].item(), 4)}
                if args.parquet:
                    result["article_id"] = rows["article_id"][i]
                print(json.dumps(result))


if __name__ == "__main__":
    main()
