"""Publish the active prototype fit. Use --reuse to publish the saved fit."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

RUN = Path(__file__).resolve().parent
PROTOTYPES = RUN / "category_prototypes"

def main(reuse):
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true")
    main(parser.parse_args().reuse)
