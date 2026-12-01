"""
model.py

A small CNN that regresses (normalized) defocus from a single TEM image.
Deliberately simple -- this is a starting point, not a final architecture.
Once this works, reasonable upgrades to try:
  - a real ResNet-18 backbone (torchvision.models.resnet18, first conv
    changed to 1 input channel)
  - predicting a discretized focus-quality score instead of raw defocus
    (more robust to label noise if you later fine-tune on human-labeled
    real data)
  - taking a *pair* of images (at two lens settings) as input to resolve
    the over/under-focus sign ambiguity, similar to some published
    fluorescence-microscopy autofocus networks
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FocusNet(nn.Module):
    def __init__(self, in_channels: int = 1):
        super().__init__()

        def block(c_in, c_out, stride=2):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.layer1 = block(16, 32)    # /2
        self.layer2 = block(32, 64)    # /4
        self.layer3 = block(64, 128)   # /8
        self.layer4 = block(128, 128)  # /16

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        out = self.head(x)
        return out  # (B, 1), normalized defocus prediction
