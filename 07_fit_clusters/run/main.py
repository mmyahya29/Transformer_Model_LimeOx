"""Publish the active prototype fit. Use --reuse to publish the saved fit."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parent
PROTOTYPES = RUN / "category_prototypes"

def historical_fit(reuse):
    if not reuse:
        for script, args in [("fit.py", []), ("bundle_encoders.py", []), ("predict.py", ["--evidence"])]:
            subprocess.run([sys.executable, str(PROTOTYPES / script), *args], check=True)
    for script in ("trace_assignment.py", "explore.py"):
        subprocess.run([sys.executable, str(PROTOTYPES / script)], check=True)
    audit = pd.read_csv(PROTOTYPES / "article_assignments.csv")
    audit[["article_id", "split", "final_cluster_id", "confidence", "passes_threshold"]].to_csv(RUN / "cluster_ids.csv", index=False)
    result = json.loads((PROTOTYPES / "results.json").read_text())
    result.update(method="supervised category prototypes", model="category_prototypes/model.pt", feature="summary")
    (RUN / "fit_summary.json").write_text(json.dumps(result, indent=2))


def publish(source, incoming=None, out=RUN / "six_class"):
    from category_prototypes.taxonomy import IDS, PARENT
    fields = ["article_id", "story_group_id", "summary", "source_label"]
    if incoming is None:
        parts = ["train.csv", "val_original.csv", "val_fresh.csv", "test.csv"]
        frame = pd.concat([pd.read_csv(source / f).rename(columns={"label": "source_label"})[fields]
                           for f in parts], ignore_index=True)
    else:
        frame = pd.read_csv(incoming)
        if "source_label" not in frame:
            sys.path.insert(0, str(PROTOTYPES))
            from predict import SummaryPredictor
            predictions = SummaryPredictor().predict_many(frame.summary.tolist())
            frame["source_label"] = [p["source_label"] for p in predictions]
        frame = frame[fields].copy()
    if frame[fields].isna().any().any() or frame.article_id.duplicated().any():
        raise ValueError("Expected distinct article IDs and complete summaries, story groups and source labels")
    frame["cluster"] = frame.source_label.map(lambda s: IDS[PARENT[s]])
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "cluster_ids.csv", index=False)
    print("Published", len(frame), "six-category assignments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=RUN.parents[1] /
                        "09_split_dataset/run/additional_100k/real_through_batch_0005")
    parser.add_argument("--input", type=Path, help="CSV of summaries with article_id and story_group_id")
    parser.add_argument("--output-dir", type=Path, default=RUN / "six_class")
    parser.add_argument("--refit-teacher", action="store_true", help="Rebuild historical fine prototypes")
    parser.add_argument("--reuse", action="store_true", help="Refresh historical fine fit reports")
    args = parser.parse_args()
    if args.refit_teacher or args.reuse:
        historical_fit(args.reuse)
    publish(args.source, args.input, args.output_dir)
