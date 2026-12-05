"""Learn ten category centers in a semantic space using summary embeddings."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VECTORS = ROOT / "06_embed_summaries/run/vectors"
BGE = VECTORS / "candidates/bge-small-en-v1.5"
CATEGORY_NAMES = ["market", "health", "sports", "world", "science", "entertainment", "politics", "technology", "energy", "other"]
SEED = 42


from prototype_model import PrototypeModel, FittedPrototypes


def load_data():
    cols = ["article_id", "split", "summary", "story_group_id", "ai_reference_category"]
    data = pd.read_csv(BGE / "processed_data.csv", usecols=cols)
    assert data.article_id.is_unique and data[cols].notna().all().all()
    assert data.groupby("story_group_id").split.nunique().max() == 1
    features = []
    for folder in [VECTORS, BGE]:
        index = pd.read_csv(folder / "embedding_index.csv").set_index("article_id")
        rows = index.loc[data.article_id, "embedding_row"].to_numpy()
        matrix = torch.from_numpy(np.load(folder / "embeddings.npy")[rows]).float()
        features.append(F.normalize(matrix))
    return data, features


def metrics(y, pred, k):
    return precision_recall_fscore_support(y, pred, labels=np.arange(k), zero_division=0)


def main():
    torch.set_num_threads(4)
    data, features = load_data()
    train, val, test = [np.flatnonzero(data.split.eq(s)) for s in ("train","validation","test")]
    # Keep category IDs compatible with the named ten-cluster archive.
    names = CATEGORY_NAMES
    assert set(names) == set(data.ai_reference_category.iloc[train]) and len(names) == 10
    y = torch.tensor(pd.Categorical(data.ai_reference_category, categories=names).codes.copy()).long()
    assert y.min() >= 0
    select, calibrate = train_test_split(val, test_size=.5, random_state=SEED, stratify=y[val])
    best_score = -1
    history = []
    class_history = []
    for mode in ["minilm", "bge", "both"]:
        torch.manual_seed(SEED)
        x = {"minilm":features[0], "bge":features[1]}.get(mode)
        if x is None:
            x = torch.cat(features, dim=1)
        model = PrototypeModel(x.shape[1], len(names))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012)
        for epoch in range(1, 17):
            model.train()
            for idx in torch.tensor(train)[torch.randperm(len(train))].split(512):
                loss = F.cross_entropy(model(x[idx]), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                pred = model(x[select]).argmax(1)
            p,r,f,_ = metrics(y[select], pred, len(names))
            for c, name in enumerate(names):
                class_history.append(dict(category=name, encoder=mode, epoch=epoch,
                                          precision=p[c], recall=r[c], f1=f[c], support=int((y[select]==c).sum())))
            history.append(dict(mode=mode, epoch=epoch, macro_precision=p.mean(), macro_recall=r.mean(), macro_f1=f.mean()))
            if f.mean() > best_score:
                best_score = f.mean()
                best = dict(mode=mode, input_dim=x.shape[1], epoch=epoch, names=names, state=deepcopy(model.state_dict()))
        print(mode, "complete", flush=True)
    pd.DataFrame(class_history).to_csv(HERE / "validation_by_category.csv", index=False)
    pd.DataFrame(history).to_csv(HERE / "validation_search.csv", index=False)
    from improve import choose_fit
    best, x = choose_fit(best, data, features, y, train, select)
    publish(best, x, data, y, train, test, calibrate)


def publish(best, x, data, y, train, test, calibrate):
    names = best["names"]
    model = FittedPrototypes(best)
    model.eval()
    with torch.no_grad():
        probs = torch.cat([model(batch).softmax(1) for batch in x.split(1024)]).numpy()
    pred = probs.argmax(1)
    confidence = probs.max(1)
    truth = y.numpy()
    thresholds = []
    # Pick the broadest calibration prefix reaching 90% observed precision,
    # with at least 20 predictions and no split ties. Unsupported classes abstain.
    for c in range(len(names)):
        ids = calibrate[pred[calibrate] == c]
        ids = ids[np.argsort(-confidence[ids], kind="stable")]
        n = np.arange(1,len(ids)+1)
        precision = (truth[ids] == c).cumsum() / n
        ends = np.r_[confidence[ids][1:] != confidence[ids][:-1], True] if len(ids) else []
        ok = np.flatnonzero((n >= 20) & (precision >= .9) & np.asarray(ends,dtype=bool))
        thresholds.append(float(confidence[ids[ok[-1]]]) if len(ok) else 1.01)
    best["thresholds"] = thresholds
    torch.save(best, HERE / "model.pt")
    accept = confidence >= np.array(thresholds)[pred]
    results = []
    p, r, f, n = metrics(truth[test], pred[test], len(names))
    for c, name in enumerate(names):
        chosen = test[pred[test] == c]
        kept = chosen[accept[chosen]]
        results.append(dict(method="prototype", cluster=c, category=name, precision=p[c], recall=r[c],
                            f1=f[c], support=n[c], assigned=len(chosen), accepted=len(kept),
                            accepted_precision=(truth[kept]==c).mean() if len(kept) else None,
                            accepted_recall=(truth[kept]==c).sum()/n[c]))
    pd.DataFrame(results).to_csv(HERE / "test_by_category.csv", index=False)
    cm = confusion_matrix(truth[test],pred[test],labels=range(len(names)))
    pd.DataFrame(cm,index=names,columns=names).rename_axis("reference").to_csv(HERE / "test_confusion.csv")
    data["final_cluster_id"] = pred
    data["proposed_category"] = np.array(names)[pred]
    data["confidence"] = confidence
    data["passes_threshold"] = accept
    data.drop(columns=["summary","story_group_id"]).to_csv(HERE / "article_assignments.csv",index=False)
    review = []
    for c in range(len(names)):
        target = train[(pred[train]==c) & (truth[train]==c)]
        failures = test[(pred[test]==c) & (truth[test]!=c)]
        for kind, ids in [("closest training examples",target),("confident test errors",failures)]:
            for i in ids[np.argsort(-probs[ids,c])[:4]]:
                review.append(dict(category=names[c], kind=kind, article_id=data.article_id.iat[i], reference=names[truth[i]],
                                   score=probs[i,c], summary=data.summary.iat[i]))
    pd.DataFrame(review).to_csv(HERE / "examples.csv", index=False)
    summary = dict(mode=best["mode"],epoch=best["epoch"],rows=len(data), test_rows=len(test),
                   accuracy=accuracy_score(truth[test],pred[test]),macro_precision=p.mean(),macro_recall=r.mean(),macro_f1=f.mean(),
                   accepted_test_rows=int(accept[test].sum()), accepted_accuracy=float((truth[test]==pred[test])[accept[test]].mean()))
    summary["feature_recipe"] = best.get("feature_recipe","semantic")
    (HERE / "results.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__ == "__main__":
    main()
