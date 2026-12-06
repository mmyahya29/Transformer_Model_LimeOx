"""Score new summaries and measure sentence contributions against the closest rival."""
from taxonomy import IDS, PARENT
from neighbors import neighborhood
from prototype_model import FittedPrototypes
import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sentence_transformers import SentenceTransformer
from pathlib import Path
from cues import encode_cues

HERE = Path(__file__).resolve().parent




class SummaryPredictor:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        torch.set_num_threads(4)
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        self.cues = state.get("cues")
        self.names = state["names"]
        self.thresholds = state["thresholds"]
        self.model = FittedPrototypes(state)
        self.memory = state.get("memory")
        self.model.eval()
        self.encoders = []
        for name in ("minilm","bge"):
            if state["mode"] in ("both", name):
                encoder = SentenceTransformer(str(folder / "encoders" / name), device="cpu", local_files_only=True)
                encoder = torch.ao.quantization.quantize_dynamic(encoder, {torch.nn.Linear}, dtype=torch.qint8)
                self.encoders.append(encoder)

    @torch.no_grad()
    def scores(self, summaries):
        vectors = [F.normalize(model.encode(summaries, convert_to_tensor=True,
                   normalize_embeddings=True, batch_size=64, show_progress_bar=False)) for model in self.encoders]
        bge_vectors = vectors[-1]
        if self.cues is not None:
            vectors.append(.11 * encode_cues(summaries,self.cues))
        if self.memory is not None:
            vectors.append(.65*neighborhood(bge_vectors,self.memory))
        return self.model(torch.cat(vectors, dim=1))

    def predict_many(self, summaries, *, fine=False):
        texts = list(summaries)
        if any(not isinstance(text,str) or not text.strip() for text in texts):
            raise ValueError("Each summary must be a nonempty string.")
        rows = []
        for start in range(0,len(texts),128):
            probabilities = self.scores(texts[start:start+128]).softmax(1)
            scores, indices = probabilities.max(1)
            for score, c in zip(scores.tolist(),indices.tolist()):
                source = self.names[c]
                parent = PARENT[source]
                rows.append(dict(cluster=c if fine else IDS[parent], category=source if fine else parent, source_label=source, score=score,
                                 passes_threshold=score >= self.thresholds[c]))
        return rows

    def predict(self, summary):
        return self.predict_many([summary])[0]


def evidence(predictor):
    from fit import ROOT, BGE
    sys.path.insert(0,str(ROOT / "03_nvidia_summarization/run"))
    from summarize_articles import summary_sentences
    assigned = pd.read_csv(HERE / "article_assignments.csv")
    summaries = pd.read_csv(BGE / "processed_data.csv",usecols=["article_id","summary"])
    validation = assigned[assigned.split.eq("validation")].merge(summaries, validate="one_to_one")
    rows = []
    texts = []
    for name in predictor.names:
        group = validation[validation.ai_reference_category.eq(name)]
        for article in group.sample(n=min(12,len(group)),random_state=42).itertuples():
            sentences = summary_sentences(article.summary)
            start = len(texts)
            texts.append(article.summary)
            texts.extend(" ".join(sentences[:i]+sentences[i+1:]) for i in range(len(sentences)))
            rows.append((article,name,sentences,start))
    logits = predictor.scores(texts).numpy()
    evidence_rows = []
    for article,name,sentences,start in rows:
        c = predictor.names.index(name)
        rivals = logits[start].copy()
        rivals[c] = -np.inf
        rival = int(rivals.argmax())
        margins = logits[start:start+1+len(sentences), c] - logits[start:start+1+len(sentences), rival]
        drops = margins[0] - margins[1:]
        i = int(drops.argmax())
        evidence_rows.append(dict(reference=name, article_id=article.article_id, predicted=predictor.names[logits[start].argmax()],
                                  closest_alternative=predictor.names[rival], margin=float(margins[0]), margin_drop=float(drops[i]),
                                  influential_sentence=sentences[i], summary=article.summary))
    pd.DataFrame(evidence_rows).to_csv(HERE / "sentence_evidence.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--summary")
    mode.add_argument("--evidence",action="store_true")
    mode.add_argument("--input", type=Path, help="CSV with a summary column")
    parser.add_argument("--output",type=Path,help="Destination for labeled CSV")
    args = parser.parse_args()
    if args.input and (args.output is None or args.output.resolve() == args.input.resolve()):
        parser.error("--input requires a separate --output path")
    predictor = SummaryPredictor()
    if args.evidence:
        evidence(predictor)
    elif args.input:
        import os
        import tempfile
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".csv", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            for i, part in enumerate(pd.read_csv(args.input,chunksize=512,keep_default_na=False)):
                predictions = predictor.predict_many(part["summary"])
                for column in ("cluster","category","source_label","score","passes_threshold"):
                    part[column] = [row[column] for row in predictions]
                part.to_csv(pending,mode="a",header=i==0,index=False)
            os.replace(pending,args.output)
        finally:
            pending.unlink(missing_ok=True)
    else:
        print(json.dumps(predictor.predict(args.summary),indent=2))
