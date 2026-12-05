"""Generate both encoder inputs required by the stage 07 fit."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    features = [sys.executable, str(folder / "features.py")]
    subprocess.run(features, check=True)
    subprocess.run([*features, "--model", "BAAI/bge-small-en-v1.5", "--output-dir",
                    str(folder / "vectors/candidates/bge-small-en-v1.5")], check=True)
