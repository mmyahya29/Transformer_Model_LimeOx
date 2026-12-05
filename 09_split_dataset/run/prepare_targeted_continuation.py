"""Prepare a targeted continuation using real new stories and the original validation benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from augment_training_summaries import augment, MAX_VARIANTS

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "09_split_dataset/run"
CLEAN = ROOT / "02_clean/run"
TRAIN = ROOT / "10_train_classifier/run"
BASE = TRAIN / "artifacts/weighted_sqrt"
FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}
FIELDS = ["article_id", "summary", "label", "label_id", "story_group_id"]
KEYS = ["article_id", "story_group_id", "url_normalized", "body_hash", "summary_key", "title_key"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(split_dir, clean_files):
    parts = []
    for split, filename in FILES.items():
        rows = pd.read_csv(split_dir / filename, dtype={"article_id": str, "story_group_id": str})
        parts.append(rows[FIELDS].assign(partition=split))
    rows = pd.concat(parts, ignore_index=True)
    meta = pd.concat([pd.read_parquet(path, columns=["article_id", "url_normalized", "body_hash", "title"])
                      for path in clean_files], ignore_index=True)
    # Cumulative splits can have already deduplicated repeated articles across batches.
    meta = meta.drop_duplicates("article_id", keep="first")
    rows = rows.merge(meta, on="article_id", how="left", validate="one_to_one", indicator=True)
    if rows["_merge"].ne("both").any() or rows[FIELDS].isna().any().any():
        raise ValueError("Incomplete split metadata or missing model fields")
    for field in ["summary", "title"]:
        rows[field + "_key"] = rows[field].fillna("").str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
    return rows


def prepare(run_name, count):
    root = SPLITS / run_name
    cumulative = root / f"cumulative_through_batch_{count:04d}"
    dest = root / f"targeted_through_batch_{count:04d}"
    dest.mkdir(exist_ok=True)
    original = load(SPLITS, [CLEAN / "clean.parquet"])
    fresh = load(cumulative, [CLEAN / run_name / f"batch_{i:04d}/clean.parquet" for i in range(1, count+1)])
    mapping = original[["label", "label_id"]].drop_duplicates().set_index("label").label_id
    if not fresh.label.map(mapping).eq(fresh.label_id).all():
        raise ValueError("Fresh labels differ from the retained class mapping")
    reject = pd.Series(False, index=fresh.index)
    for field in KEYS:
        values = fresh[field]
        present = values.notna() & values.ne("")
        reject |= present & (values.isin(original[field]) | values.duplicated(keep=False))
    eligible = fresh.loc[~reject]
    train = original.loc[original.partition.eq("train")]
    counts = train.label.value_counts()
    cap = int(counts.median())
    report = pd.read_json(BASE / "validation_report.json", typ="series")
    audit = pd.DataFrame(index=counts.index)
    audit["original_train"] = counts
    audit["validation_f1"] = [report[c]["f1-score"] for c in counts.index]
    audit["validation_recall"] = [report[c]["recall"] for c in counts.index]
    audit["eligible_new_train"] = eligible.loc[eligible.partition.eq("train")].label.value_counts().reindex(counts.index, fill_value=0)
    audit["target"] = counts < cap
    additions = []
    for label in audit.index[audit.target]:
        pool = eligible.loc[eligible.partition.eq("train") & eligible.label.eq(label)]
        additions.append(pool.sort_values("article_id").head(cap - counts[label]))
    added = pd.concat(additions, ignore_index=True)
    audit["added"] = added.label.value_counts().reindex(counts.index, fill_value=0)
    audit["final_train"] = counts + audit.added
    audit["target_shortfall"] = (cap - audit.final_train).clip(lower=0).where(audit.target, 0)
    combined = pd.concat([train, added], ignore_index=True)
    # Preserve the original validation comparison and use fresh, unseen stories for final testing.
    val = original.loc[original.partition.eq("validation")]
    test = eligible.loc[eligible.partition.eq("test")]
    if set(test.label) != set(counts.index):
        raise ValueError("Fresh test split lacks a class")
    for field in KEYS:
        held = set(test[field].dropna()) - {""}
        if held.intersection(combined[field]) or held.intersection(val[field]):
            raise ValueError(f"Fresh test overlap on {field}")
    for field in ["article_id", "story_group_id"]:
        if set(combined[field]) & set(val[field]):
            raise ValueError(f"Validation overlap on {field}")
    held = pd.concat([original.loc[original.partition.ne("train")], fresh.loc[fresh.partition.ne("train")]])
    used = set(original.summary_key) | set(fresh.summary_key)
    paths = [CLEAN / "clean.parquet"] + [CLEAN / run_name / f"batch_{i:04d}/clean.parquet" for i in range(1, count+1)]
    synthetic = augment(combined, audit.target_shortfall, held, used, paths)
    audit["real_train"] = audit.final_train
    audit["augmented"] = synthetic.label.value_counts().reindex(counts.index, fill_value=0)
    audit["final_train"] += audit.augmented
    audit["target_shortfall"] = (cap - audit.final_train).clip(lower=0)
    parents = combined.set_index("article_id")
    for field in ["story_group_id", "label", "label_id"]:
        if not synthetic.parent_article_id.map(parents[field]).eq(synthetic[field]).all():
            raise ValueError(f"Augmented row disagrees with its training parent on {field}")
    combined = pd.concat([combined, synthetic], ignore_index=True)
    if not combined.article_id.is_unique or set(synthetic.story_group_id) & set(held.story_group_id):
        raise ValueError("Invalid augmentation identity or split isolation")
    # Full article inventory. Original rows take precedence on repeated IDs.
    # Keep the recorded source partition separate from inclusion in the final experiment.
    inventory = pd.concat([
        original[FIELDS + ["partition"]].assign(corpus="original"),
        fresh[FIELDS + ["partition"]].assign(corpus="additional"),
    ], ignore_index=True).drop_duplicates("article_id", keep="first").rename(
        columns={"partition": "source_partition"})
    inventory["final_role"] = "reserve"
    for role, frame in [("train", combined), ("validation", val), ("test", test)]:
        inventory.loc[inventory.article_id.isin(frame.article_id), "final_role"] = role
    inventory.to_parquet(dest / "combined_articles.parquet", index=False)
    synthetic.drop(columns="summary").to_csv(dest / "augmentation_lineage.csv", index=False)
    for frame, filename in [(combined,"train.csv"), (val,"val.csv"), (test,"test.csv")]:
        frame[FIELDS].to_csv(dest / filename, index=False)
    audit.rename_axis("category").to_csv(dest / "balance_report.csv")
    manifest = {"batches":count, "median_train_target":cap, "policy":"real rows first, augment remaining deficits to original median", "max_variants_per_parent":MAX_VARIANTS, "augmented":len(synthetic),
                "combined_unique_articles":len(inventory), "original_rows":len(original),
                "fresh_rows":len(fresh), "excluded_matching_rows":int(reject.sum()),
                "added":len(added), "train":len(combined), "validation":len(val), "fresh_test":len(test),
                "identity_fields":KEYS, "split_sha256":{f:digest(dest/f) for f in FILES.values()}}
    (dest / "selection.json").write_text(json.dumps(manifest, indent=2))
    print(audit.to_string(), flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="additional_100k")
    parser.add_argument("--batches", type=int, default=5)
    args = parser.parse_args()
    prepare(args.run_name, args.batches)
