"""A small causal temporal convolutional network."""

import torch
from torch import nn
from torch.nn import functional as F

from .features import DIM

DILATIONS = (1, 2, 4, 8, 16)
CONTEXT = 1 + 2 * sum(DILATIONS)
WIDTH = 24


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.left, 0)))
        return x + F.silu(self.norm(y.transpose(1, 2))).transpose(1, 2)


class Detector(nn.Module):
    def __init__(self, inputs=DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(inputs, WIDTH, 1), *(Block(d) for d in DILATIONS), nn.Conv1d(WIDTH, 1, 1)
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2)).squeeze(1)


class Step(nn.Module):
    """One hop for a stream. Only activations needed by future convolutions persist."""

    def __init__(self, detector):
        super().__init__()
        self.layers = detector.net

    def forward(self, x, state):
        h = self.layers[0](x.transpose(1, 2))
        keep = []
        start = 0
        for layer in self.layers[1:-1]:
            end = start + layer.left
            buf = torch.cat((state[:, :, start:end], h), dim=2)
            keep.append(buf[:, :, 1:])
            y = layer.conv(buf)
            h = h + F.silu(layer.norm(y.transpose(1, 2))).transpose(1, 2)
            start = end
        return self.layers[-1](h).sigmoid().reshape(-1), torch.cat(keep, dim=2)
