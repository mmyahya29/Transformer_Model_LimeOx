"""Semantic neighborhood features. Only reserved training summaries enter the memory."""
import torch
from torch.nn import functional as F

@torch.no_grad()
def neighborhood(query, memory):
    reference = memory["vectors"]
    targets = memory["targets"]
    rows = []
    for batch in query.split(256):
        similarities = batch @ reference.T
        similarities.masked_fill_(similarities >= .9999, -2)
        values, indices = similarities.topk(48)
        labels = F.one_hot(targets[indices].long(),num_classes=10).float()
        parts = []
        for k in (6,48):
            w = (values[:,:k]*23).softmax(dim=1)
            parts.append((labels[:,:k]*w.unsqueeze(-1)).sum(dim=1))
        rows.append(torch.cat(parts,1))
    return torch.cat(rows)
