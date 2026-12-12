"""
ResNet-20 with option A shortcuts (zero-padding), as the HSA authors used (their e-mail, 11 Dec 2026).

The only change from software/models/resnet20.py: when a block changes size (stride 2, more channels), the shortcut
takes every second pixel and pads the new channels with zeros, instead of a 1x1 conv + BN. So there are no 1x1
convs at all. Widths stay 16-32-64: HSA's Table III lists 268K parameters and 30.3K indices for ResNet-20, which
matches these widths (29,744 3x3 kernels, the same as ours).

Everything else (blocks, initialisation, classifier) is inherited unchanged from our ResNet20.
"""

import os
import sys

import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.resnet20 import ResNet20, BasicBlock, build_model as build_model_b      # noqa: E402


class ShortcutA(nn.Module):
    """Option A shortcut: subsample by 2 and zero-pad the extra channels (no parameters)."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.stride = stride
        extra = out_channels - in_channels
        self.pad = (extra // 2, extra - extra // 2)

    def forward(self, x):
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, self.pad[0], self.pad[1]))


class ResNet20A(ResNet20):
    """CIFAR ResNet with option A shortcuts."""

    def _make_layer(self, out_channels, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = ShortcutA(self.in_channels, out_channels, stride)
        layers = [BasicBlock(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)


def build_model(name='resnet20', num_classes=10):
    """'resnet20a' / 'resnet56a' are option A; any other name falls back to the original builder."""
    if name == 'resnet20a':
        return ResNet20A(num_classes=num_classes)
    if name == 'resnet56a':
        return ResNet20A(num_classes=num_classes, depth=56)
    return build_model_b(name, num_classes=num_classes)
