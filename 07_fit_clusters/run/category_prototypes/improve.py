"""Compare frozen semantic features with training-derived summary phrase evidence."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from fit import HERE, PrototypeModel, load_data, metrics, publish
from cues import combine, fit_cues
from neighbors import neighborhood


def choose_fit(baseline, data, features, y, train, select):
    names = baseline["names"]
    build = lambda dim: PrototypeModel(dim,len(names))
    net = build(baseline["input_dim"])
    net.load_state_dict(baseline["state"])
    net.eval()
    x0 = combine(features, baseline["mode"])
    with torch.no_grad():
        pred = net(x0[select]).argmax(1)
    def measure(pred):
        return (float((pred==y[select]).float().mean()), float(metrics(y[select],pred,len(names))[2].mean()))
    base_acc, base_f = measure(pred)
    best_acc, best_f = base_acc, base_f
    best = baseline
    rows = [dict(recipe="baseline",encoder=baseline["mode"],epoch=baseline["epoch"],accuracy=base_acc,macro_f1=base_f)]
    cues, train_cues, final_cues = fit_cues(data.summary,y.numpy(),train)
    print("Out-of-fold word and phrase evidence ready.",flush=True)
    memory = dict(vectors=features[1][train].contiguous(),targets=y[train].to(torch.uint8))
    near = neighborhood(features[1],memory)
    print("Training-neighbor features ready.",flush=True)
    with torch.no_grad():
        baseline_scores = net(x0[select])
    for mode, use_phrases in [("bge",False),("both",True)]:
        recipe = "semantic + neighbors" + (" + phrases" if use_phrases else "")
        torch.manual_seed(42)
        x = torch.cat([combine(features,mode,train_cues if use_phrases else None),.65*near],1)
        net = build(x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(),lr=.001)
        for epoch in range(1,17):
            net.train()
            for idx in torch.tensor(train)[torch.randperm(len(train))].split(512):
                loss = F.cross_entropy(net(x[idx]), y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                scores = net(x[select])
            for blend in ((0.,.35,.60) if mode in (baseline["mode"],"both") else (0.,)):
                acc,f1 = measure(((1-blend)*scores+blend*baseline_scores).argmax(1))
                rows.append(dict(recipe=recipe,encoder=mode,epoch=epoch,baseline_weight=blend,accuracy=acc,macro_f1=f1))
                if acc>base_acc and f1>=base_f and (acc,f1)>(best_acc,best_f):
                    best_acc,best_f=acc,f1
                    best=dict(mode=mode,input_dim=x.shape[1],epoch=epoch,names=names,state=deepcopy(net.state_dict()),
                              memory=memory,feature_recipe=recipe,baseline=baseline,baseline_weight=blend)
                    if use_phrases:
                        best["cues"]=cues
        print(mode, "validation best",best_acc,best_f,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"improvement_validation.csv",index=False)
    result = combine(features,best["mode"],final_cues if "cues" in best else None)
    if "memory" in best:
        result = torch.cat([result,.65*near],1)
    return best, result


if __name__=="__main__":
    torch.set_num_threads(4)
    old=torch.load(HERE/"model.pt",weights_only=True)
    if "memory" in old or "cues" in old:
        raise SystemExit("Use stage 07 main.py for a fresh baseline and comparison.")
    data,features=load_data()
    train,val,test=[np.flatnonzero(data.split.eq(s)) for s in ("train","validation","test")]
    y=torch.tensor(pd.Categorical(data.ai_reference_category,categories=old["names"]).codes.copy()).long()
    select,cal=train_test_split(val,test_size=.5,random_state=42,stratify=y[val])
    best,x=choose_fit(old,data,features,y,train,select)
    publish(best,x,data,y,train,test,cal)
