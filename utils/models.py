"""AbiOmics model: a single-layer perceptron.

One linear layer from the marker genes to the classes with an independent sigmoid on each output
(one-vs-rest logistic units), so the class scores do not sum to one. The layer sits inside an
nn.Sequential named `classifier`, so checkpoints written by v1.1 (state-dict keys classifier.0.*) load unchanged.
"""
import torch
import torch.nn as nn


class SingleLayerPerceptron(nn.Module):
    def __init__(self, dim1=0, label_dim=5):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(dim1, label_dim))

    def forward(self, x):
        return torch.sigmoid(self.classifier(x))
