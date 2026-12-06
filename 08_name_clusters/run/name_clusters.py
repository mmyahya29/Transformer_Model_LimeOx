"""Finalize each prototype ID using the category order saved with the model."""
from pathlib import Path
import hashlib
import json
import shutil
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

RUN = Path(__file__).resolve().parent
FIT = RUN.parents[1] / "07_fit_clusters/run"
SOURCE = FIT / "category_prototypes"

def historical_names():
    import torch
    model_path = SOURCE / "model.pt"
    names = torch.load(model_path, weights_only=True, map_location="cpu")["names"]
    ids = pd.read_csv(FIT / "cluster_ids.csv").set_index("article_id", verify_integrity=True)
    review = pd.read_csv(SOURCE / "article_assignments.csv").set_index("article_id", verify_integrity=True)
    pd.testing.assert_frame_equal(ids, review[ids.columns], check_like=True)
    labels = ids.final_cluster_id.map(dict(enumerate(names))).rename("label")
    if len(set(names)) != 10 or labels.isna().any() or not labels.eq(review.proposed_category).all():
        raise ValueError("Prototype IDs and model categories disagree.")
    final = ids[["split", "final_cluster_id"]].rename(columns={"final_cluster_id":"label_id"}).assign(label=labels)
    final.to_csv(RUN / "article_assignments.csv")
    counts = final.groupby(["label_id","label","split"]).size().unstack(fill_value=0)
    counts["articles"] = counts.sum(axis=1)
    counts.to_csv(RUN / "cluster_names.csv")
    metrics = []
    splits = {}
    for split, part in final.groupby("split"):
        ref = review.loc[part.index, "ai_reference_category"]
        report = classification_report(ref, part.label, labels=names, output_dict=True, zero_division=0)
        metrics.extend(dict(split=split, category=name, **report[name]) for name in names)
        splits[split] = dict(rows=len(part), agreement=report["accuracy"], macro_f1=report["macro avg"]["f1-score"])
        matrix = pd.DataFrame(confusion_matrix(ref, part.label, labels=names), index=names, columns=names)
        matrix.rename_axis("AI reference").to_csv(RUN / f"{split}_confusion.csv")
    pd.DataFrame(metrics).to_csv(RUN / "category_metrics.csv",index=False)
    for asset in ["article_explorer.html", "cluster_map.png"]:
        shutil.copyfile(SOURCE / asset, RUN / asset)
    summary = dict(label_source="nearest supervised category prototype", rows=len(final), splits=splits,
                   all_assignments_final=True, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2))


def main(source_file, out):
    import sys
    sys.path.insert(0, str(SOURCE))
    from taxonomy import IDS, NAMES, PARENT
    frame = pd.read_csv(source_file)
    frame["label"] = frame.source_label.map(PARENT)
    if frame.article_id.duplicated().any() or not frame.label.map(IDS).eq(frame.cluster).all():
        raise ValueError("Stage 07 cluster IDs disagree with the public taxonomy")
    frame = frame.rename(columns={"cluster":"label_id"})
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "article_assignments.csv", index=False)
    frame.groupby(["label_id","label"]).size().rename("articles").to_csv(out / "cluster_names.csv")
    if not (SOURCE / "article_assignments.csv").is_file():
        print("Published", len(frame), "labels. Historical teacher audit unavailable.")
        return
    audit = pd.read_csv(SOURCE / "article_assignments.csv")
    held = audit.loc[audit.split.eq("test")]
    ref = held.ai_reference_category.map(PARENT)
    pred = held.proposed_category.map(PARENT)
    report = classification_report(ref, pred, labels=NAMES, output_dict=True, zero_division=0)
    (out / "teacher_test_report.json").write_text(json.dumps(report, indent=2))
    print("Published", len(frame), "labels. Held-out teacher agreement:", report["accuracy"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=FIT / "six_class/cluster_ids.csv")
    parser.add_argument("--output-dir", type=Path, default=RUN / "six_class")
    args = parser.parse_args()
    main(args.input, args.output_dir)
