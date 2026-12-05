"""Build the real-only continuation from the original and first five fresh partitions."""
from pathlib import Path
from shutil import copyfile
import json
import pandas as pd
from prepare_targeted_continuation import CLEAN, SPLITS, KEYS, FIELDS, load, digest

DEST = SPLITS / "additional_100k/real_through_batch_0005"


def main():
    collection = "additional_100k"
    old = load(SPLITS, [CLEAN / "clean.parquet"])
    fresh = load(SPLITS / collection / "cumulative_through_batch_0005",
                 [CLEAN / collection / f"batch_{i:04d}/clean.parquet" for i in range(1, 6)])
    mapping = old[["label", "label_id"]].drop_duplicates().set_index("label").label_id
    if not mapping.is_unique or not fresh.label.map(mapping).eq(fresh.label_id).all():
        raise ValueError("Inconsistent cluster label map")
    reject = pd.Series(False, index=fresh.index)
    for k in KEYS:
        v = fresh[k]
        reject |= v.notna() & v.ne("") & (v.isin(old[k]) | v.duplicated(keep=False))
    eligible = fresh.loc[~reject]
    held = old.loc[old.partition.ne("train")]
    old_train = old.loc[old.partition.eq("train")]
    # Keep historical validation/test intact. Remove any original training collision.
    collide = pd.Series(False, index=old_train.index)
    for k in KEYS:
        collide |= old_train[k].isin(held[k].dropna().loc[lambda x: x.ne("")])
    original = old_train.loc[~collide].assign(corpus="original")
    new = eligible.loc[eligible.partition.eq("train")].assign(corpus="fresh")
    train = pd.concat([original, new], ignore_index=True)
    parts = {"train":train, "val_original":held.loc[held.partition.eq("validation")],
             "val_fresh":eligible.loc[eligible.partition.eq("validation")],
             "test":eligible.loc[eligible.partition.eq("test")]}
    DEST.mkdir(parents=True, exist_ok=True)
    previous = {k:set() for k in KEYS}
    for name, rows in parts.items():
        if set(rows.label) != set(mapping.index) or rows.article_id.duplicated().any():
            raise ValueError(f"Missing class or duplicate article in {name}")
        for k in KEYS:
            values = set(rows[k].dropna()) - {""}
            if values & previous[k]:
                raise ValueError(f"Partition collision on {k} in {name}")
            previous[k].update(values)
        columns = FIELDS + (["corpus"] if name == "train" else [])
        # Preserve the raw text for paired diagnostics. All model paths normalize at input.
        rows[columns].to_csv(DEST / f"{name}.csv", index=False, lineterminator="\n")
    # Stage 10 expects val.csv for its selection partition.
    copyfile(DEST / "val_original.csv", DEST / "val.csv")
    counts = pd.concat([original.label.value_counts(), new.label.value_counts()] +
                       [parts[n].label.value_counts() for n in ("val_original","val_fresh","test")], axis=1)
    counts.columns = ["original_train","fresh_train","original_validation","fresh_validation","fresh_test"]
    counts.sort_index().rename_axis("category").to_csv(DEST/"class_counts.csv",lineterminator="\n")
    info = {"partitions":{k:len(v) for k,v in parts.items()}, "fresh_train":len(new),
            "original_train":len(original), "excluded_original_train":int(collide.sum()),
            "excluded_fresh":int(reject.sum()), "identity_checks":KEYS,
            "augmentation_rows":0, "label_order":mapping.sort_values().index.tolist(),
            "sha256":{p.name:digest(p) for p in sorted(DEST.glob("*.csv"))}}
    (DEST/"selection.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
