"""Git clean filter. Keep executable notebook source and leave local outputs on disk."""
import json
import sys

nb = json.load(sys.stdin.buffer)
for cell in nb["cells"]:
    cell.pop("attachments", None)
    cell["metadata"] = {k: v for k, v in cell.get("metadata", {}).items() if k == "tags"}
    if cell["cell_type"] == "code":
        cell.update(outputs=[], execution_count=None)
nb["metadata"] = {k: v for k, v in nb["metadata"].items() if k in ("kernelspec", "language_info")}
sys.stdout.buffer.write((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
