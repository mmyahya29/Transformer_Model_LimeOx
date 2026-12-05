"""Restore the frozen collection CSV from the five archived, ordered batch CSVs."""
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reproduce():
    manifest = json.loads((HERE / "accepted_snapshot.json").read_text(encoding="utf-8"))
    target = HERE / manifest["output"]
    batches = []
    csv.field_size_limit(2**31 - 1)
    total = 0
    for entry in manifest["batches"]:
        path = HERE / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Changed source batch: {path}")
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            if next(reader) != manifest["columns"]:
                raise ValueError(f"Unexpected columns in {path}")
            rows = sum(1 for _ in reader)
        if rows != entry["rows"]:
            raise ValueError(f"Unexpected row count in {path}: {rows}")
        total += rows
        batches.append(path)
    if total != manifest["rows"]:
        raise ValueError(f"Snapshot row count mismatch: {total}")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as out:
            temporary = Path(out.name)
            try:
                for index, path in enumerate(batches):
                    with path.open("rb") as source:
                        if index:
                            source.readline()  # Skip this batch's BOM and header only.
                        shutil.copyfileobj(source, out)
                out.close()
                if digest(temporary) != manifest["sha256"]:
                    raise ValueError("Rebuilt CSV differs from the frozen snapshot.")
                os.replace(temporary, target)
            finally:
                out.close()
                temporary.unlink(missing_ok=True)
    if digest(target) != manifest["sha256"]:
        raise ValueError(f"Existing export differs from the frozen snapshot: {target}")
    print(f"{total:,} accepted articles across {len(batches)} batches. SHA-256 {manifest['sha256']}")


if __name__ == "__main__":
    reproduce()
