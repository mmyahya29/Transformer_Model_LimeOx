"""Bundle the exact stage 06 encoder revisions beside the selected checkpoint."""
from pathlib import Path
from sentence_transformers import SentenceTransformer
import torch

HERE = Path(__file__).resolve().parent
ENCODERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
}

if __name__ == "__main__":
    selected = torch.load(HERE / "model.pt", weights_only=True)["mode"]
    for key, (model, revision) in ENCODERS.items():
        if selected in (key, "both"):
            try:
                encoder = SentenceTransformer(model,revision=revision,device="cpu",local_files_only=True)
            except OSError:
                encoder = SentenceTransformer(model,revision=revision,device="cpu")
            encoder.save_pretrained(str(HERE / "encoders" / key))
