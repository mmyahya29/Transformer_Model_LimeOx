"""Trace one evaluated assignment from its summary embedding to its published name."""
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from fit import HERE, load_data
from prototype_model import FittedPrototypes
from cues import combine, encode_cues
from neighbors import neighborhood

def main():
    torch.set_num_threads(4)
    state = torch.load(HERE/"model.pt",weights_only=True)
    audit = pd.read_csv(HERE/"article_assignments.csv").set_index("article_id")
    data, features = load_data()
    data = data.join(audit[["proposed_category","final_cluster_id"]],on="article_id",validate="one_to_one")
    candidates = data[data.split.eq("test") & data.ai_reference_category.eq("world") & data.proposed_category.eq("politics")]
    if candidates.empty:
        candidates = data[data.split.eq("test")]
    i = int(candidates.index[0])
    row = data.loc[i]
    names = state["names"]
    cues = encode_cues([row.summary],state["cues"]) if "cues" in state else None
    x = combine([v[i:i+1] for v in features],state["mode"],cues)
    neighbors = []
    votes = {}
    if "memory" in state:
        memory = state["memory"]
        query = features[1][i:i+1]
        shares = neighborhood(query,memory)
        x = torch.cat([x,.65*shares],1)
        training = data[data.split.eq("train")].reset_index(drop=True)
        sim = (query @ memory["vectors"].T)[0]
        sim.masked_fill_(sim>=.9999,-2)
        for j in sim.topk(3).indices.tolist():
            match = training.iloc[j]
            neighbors.append(dict(article_id=match.article_id, reference=match.ai_reference_category,
                                  cosine=float(sim[j]), summary=match.summary))
        votes = {str(k):dict(zip(names, map(float,weights))) for k,weights in zip((6,48),shares.reshape(2,10))}
    with torch.no_grad():
        scores = FittedPrototypes(state).eval()(x).softmax(1)[0]
    c = int(scores.argmax())
    assert c == row.final_cluster_id and names[c] == row.proposed_category
    record = dict(article_id=row.article_id, split=row.split, summary=row.summary, ai_reference=row.ai_reference_category,
                  nearest_training_articles=neighbors, weighted_category_shares=votes,
                  top_scores={names[j]:float(scores[j]) for j in scores.argsort(descending=True)[:3]},
                  label_id=c,label=names[c])
    (HERE/"assignment_walkthrough.json").write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding="utf8")

if __name__=="__main__":
    main()
