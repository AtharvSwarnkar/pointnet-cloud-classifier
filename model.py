"""PointNet classifier with learned input and feature alignment (Qi et al., 2017)."""
import torch
from torch import nn
from torch.nn import functional as F


def point_layer(a, b):
    return nn.Sequential(nn.Conv1d(a, b, 1, bias=False), nn.BatchNorm1d(b), nn.ReLU())


class TransformNet(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.dimensions = dimensions
        self.features = nn.Sequential(point_layer(dimensions, 64), point_layer(64, 128),
                                      point_layer(128, 1024))
        self.head = nn.Sequential(nn.Linear(1024, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(),
                                  nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU())
        self.output = nn.Linear(256, dimensions * dimensions)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x = self.output(self.head(self.features(x).amax(dim=2)))
        identity = torch.eye(self.dimensions, device=x.device, dtype=x.dtype)
        return x.view(-1, self.dimensions, self.dimensions) + identity


class PointNet(nn.Module):
    def __init__(self, classes=40):
        super().__init__()
        self.input_transform = TransformNet(3)
        self.first = point_layer(3, 64)
        self.feature_transform = TransformNet(64)
        self.features = nn.Sequential(point_layer(64, 64), point_layer(64, 128), point_layer(128, 1024))
        self.head = nn.Sequential(nn.Linear(1024, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(512, 256, bias=False),
                                  nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, classes))

    def forward(self, points):
        x = points.transpose(1, 2)
        x = torch.bmm(x.transpose(1, 2), self.input_transform(x)).transpose(1, 2)
        x = self.first(x)
        transform = self.feature_transform(x)
        x = torch.bmm(x.transpose(1, 2), transform).transpose(1, 2)
        return self.head(self.features(x).amax(dim=2)), transform


def classification_loss(logits, labels, transform):
    transform = transform.float()
    identity = torch.eye(transform.shape[1], device=transform.device)[None]
    regularization = (torch.bmm(transform, transform.transpose(1, 2)) - identity).square().sum((1, 2)).mean()
    return F.cross_entropy(logits, labels, label_smoothing=0.05) + 0.001 * regularization
