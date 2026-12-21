# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Modality selection layers for the RGB-D detector."""
import torch.nn as nn

__all__ = ["GetRGBModalityTensor", "GetNPYModalityTensor"]


class GetRGBModalityTensor(nn.Module):
    def __init__(self, modality='rgb'):
        super().__init__()

        self.modality = modality

    def forward(self, x):
        return x[self.modality]

class GetNPYModalityTensor(nn.Module):
    def __init__(self, modality='npy'):
        super().__init__()

        self.modality = modality

    def forward(self, x):
        return x[self.modality]
