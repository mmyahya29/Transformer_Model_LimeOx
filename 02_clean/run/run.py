"""Build the baseline language audit, English subset and cleaned dataset."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    for script in ("detect_english.py", "filter_english.py", "preprocess_clean.py"):
        subprocess.run([sys.executable, str(folder / script)], check=True)
