import torch
from torch import nn
from torch.nn import functional as F


class PrototypeModel(nn.Module):
    """Nearest learned center by cosine similarity after projecting a summary."""
    def __init__(self, input_dim, classes):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, 256), nn.LayerNorm(256),
                                     nn.GELU(), nn.Dropout(.22), nn.Linear(256, 64))
        self.centers = nn.Parameter(torch.randn(classes, 64))

    def forward(self, x):
        return 15 * F.normalize(self.project(x)) @ F.normalize(self.centers).T




class FittedPrototypes(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.head = PrototypeModel(state["input_dim"],len(state["names"]))
        self.head.load_state_dict(state["state"])
        self.weight = state.get("baseline_weight",0.)
        if self.weight:
            old = state["baseline"]
            self.original = PrototypeModel(old["input_dim"],len(old["names"]))
            self.original.load_state_dict(old["state"])
            offset = 384 if state["mode"]=="both" and old["mode"]=="bge" else 0
            self.original_slice = slice(offset,offset+old["input_dim"])

    def project(self,x):
        learned = F.normalize(self.head.project(x))
        if self.weight:
            original = F.normalize(self.original.project(x[:,self.original_slice]))
            return torch.cat([learned*(1-self.weight)**.5,original*self.weight**.5],dim=1)
        return learned

    def forward(self,x):
        logits = self.head(x)
        if self.weight:
            return (1-self.weight)*logits+self.weight*self.original(x[:,self.original_slice])
        return logits
