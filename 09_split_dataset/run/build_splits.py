"""Build deterministic, label-stratified classifier partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSIGNMENTS = ROOT / "08_name_clusters/run/article_assignments.csv"
DEFAULT_ARTICLES = ROOT / "06_embed_summaries/run/vectors/candidates/bge-small-en-v1.5/processed_data.csv"
OUT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stratified_partition(frame: pd.DataFrame, seed: int, ratios: dict[str, float]) -> pd.Series:
    """Assign story groups to partitions while matching each label's row ratios."""
    if not np.isclose(sum(ratios.values()), 1.0):
        raise ValueError("Split ratios must sum to 1.")

    label_per_group = frame.groupby("story_group_id")["label_id"].nunique()
    if label_per_group.gt(1).any():
        raise ValueError("A story group contains multiple finalized labels and cannot be stratified safely.")

    groups = (
        frame.groupby(["story_group_id", "label_id"], as_index=False)
        .size()
        .rename(columns={"size": "rows"})
    )
    if groups.groupby("label_id").size().lt(3).any():
        raise ValueError("Every class needs at least three story groups for train/validation/test.")

    result = {}
    split_order = list(SPLITS)
    for label_id, group in groups.groupby("label_id", sort=True):
        target_rows = {name: float(group.rows.sum()) * ratios[name] for name in split_order}
        assigned_rows = {name: 0 for name in split_order}
        shuffled = group.sample(frac=1, random_state=seed + int(label_id)).sort_values(
            "rows", ascending=False, kind="stable"
        )
        for row in shuffled.itertuples(index=False):
            chosen = max(
                split_order,
                key=lambda name: (target_rows[name] - assigned_rows[name], -split_order.index(name)),
            )
            result[row.story_group_id] = chosen
            assigned_rows[chosen] += int(row.rows)

        # Guarantee one group in every partition for small classes.
        for name in split_order:
            if name not in [result[group_id] for group_id in group.story_group_id]:
                donor = max(
                    (group_id for group_id in group.story_group_id if result[group_id] != name),
                    key=lambda group_id: int(group.loc[group.story_group_id.eq(group_id), "rows"].iloc[0]),
                )
                result[donor] = name

    return frame.story_group_id.map(result).rename("split")


def build(assignments_path: Path, articles_path: Path, seed: int = 42,
          train_ratio: float = 0.8, validation_ratio: float = 0.1,
          test_ratio: float = 0.1) -> dict:
    assignments = pd.read_csv(assignments_path, usecols=["article_id", "label_id", "label"])
    articles = pd.read_csv(articles_path, usecols=["article_id", "summary", "story_group_id"])
    if not assignments.article_id.is_unique or not articles.article_id.is_unique:
        raise ValueError("Both input files must have unique article IDs.")

    frame = assignments.merge(articles, on="article_id", how="inner", validate="one_to_one")
    if len(frame) != len(assignments) or len(frame) != len(articles):
        raise ValueError("The finalized labels and article metadata do not join one-to-one.")
    if frame[["summary", "story_group_id", "label"]].isna().any().any():
        raise ValueError("Missing required split field.")
    if set(frame.label_id.unique()) != set(range(10)):
        raise ValueError("Expected finalized label IDs 0 through 9.")
    if frame.groupby("label_id").label.nunique().ne(1).any():
        raise ValueError("A finalized label ID maps to multiple category names.")

    ratios = {"train": train_ratio, "validation": validation_ratio, "test": test_ratio}
    frame["label_id"] = frame.label_id.astype("int8")
    frame["split"] = stratified_partition(frame, seed, ratios)
    if frame.split.isna().any():
        raise ValueError("Some articles were not assigned to a split.")
    if frame.groupby("story_group_id").split.nunique().gt(1).any():
        raise ValueError("Story-group leakage across splits.")

    frame = frame[["article_id", "summary", "label", "label_id", "split", "story_group_id"]]
    counts = {}
    for split, filename in (("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")):
        part = frame[frame.split.eq(split)].drop(columns="split").reset_index(drop=True)
        if part.empty or set(part.label_id) != set(frame.label_id):
            raise ValueError(f"Split {split} is empty or missing a finalized class.")
        part.to_csv(OUT / filename, index=False, encoding="utf-8")
        counts[split] = {
            "rows": len(part),
            "classes": {str(int(k)): int(v) for k, v in part.label_id.value_counts().sort_index().items()},
            "story_groups": int(part.story_group_id.nunique()),
        }

    report = {
        "rows": len(frame),
        "label_source": "nearest supervised prototype ID from step 08",
        "display_names_source": "category order in the frozen prototype model",
        "ai_article_labels_in_output": False,
        "input_assignments_sha256": sha256(assignments_path),
        "input_article_metadata_sha256": sha256(articles_path),
        "columns": list(frame.drop(columns="split").columns),
        "split_counts": counts,
        "split_strategy": "deterministic stratification by final label_id with story-group protection",
        "split_ratios": ratios,
        "random_seed": seed,
        "balancing": "class proportions are stratified across partitions; any later resampling applies to train only",
        "model_text": "summary",
    }
    (OUT / "split_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report



def publish_six(source, out, seed=42):
    import sys
    sys.path.insert(0, str(ROOT / "07_fit_clusters/run/category_prototypes"))
    from taxonomy import NAMES, IDS
    frame = pd.read_csv(source)
    if frame.article_id.duplicated().any() or not frame.label.map(IDS).eq(frame.label_id).all():
        raise ValueError("Invalid finalized assignments")
    membership = stratified_partition(frame, seed, dict(zip(SPLITS, (.70, .15, .15))))
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    files = {}
    columns = ["article_id", "summary", "label", "label_id", "story_group_id", "source_label"]
    for partition, filename in zip(SPLITS, ("train.csv", "val.csv", "test.csv")):
        part = frame.loc[membership.eq(partition), columns]
        if set(part.label) != set(NAMES):
            raise ValueError(f"Missing categories in {partition}")
        part.to_csv(out / filename, index=False, lineterminator="\n")
        counts[partition] = len(part)
        files[filename] = {"sha256": sha256(out / filename), "rows": len(part)}
    (out / "summary.json").write_text(json.dumps({"classes": NAMES, "files": files,
        "seed": seed, "split_counts": counts, "ratios": [.7, .15, .15]}, indent=2))
    import zipfile
    from taxonomy import PARENT
    table = pd.crosstab(membership, frame.label).reindex(index=SPLITS, columns=NAMES)
    table.rename_axis("split").to_csv(out / "class_counts.csv", lineterminator="\n")
    files["class_counts.csv"] = {"rows": len(table), "sha256": sha256(out / "class_counts.csv")}
    manifest = {"files": files, "total_rows": len(frame), "output_labels": NAMES,
                "split_counts": counts, "merge_map": PARENT, "seed": seed}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(out / "six_class_training_inputs.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in [*files, "manifest.json"]:
            archive.write(out / name, name)
    print(counts)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the six-category story-group split and Colab bundle.")
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUT / "six_class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--historical-ten", action="store_true", help="Rebuild the older 80/10/10 baseline")
    parser.add_argument("--articles", type=Path, help="Joined metadata for the historical ten-category route")
    parser.add_argument("--train-ratio", type=float, help="Historical ten-class split override")
    parser.add_argument("--validation-ratio", type=float)
    parser.add_argument("--test-ratio", type=float)
    args = parser.parse_args()
    overrides = (args.train_ratio, args.validation_ratio, args.test_ratio)
    if args.historical_ten or args.articles or any(r is not None for r in overrides):
        ratios = [r if r is not None else default for r, default in zip(overrides, (.8, .1, .1))]
        build(args.assignments or DEFAULT_ASSIGNMENTS, args.articles or DEFAULT_ARTICLES, args.seed, *ratios)
    else:
        publish_six(args.assignments or ROOT / "08_name_clusters/run/six_class/article_assignments.csv", args.output_dir, args.seed)
