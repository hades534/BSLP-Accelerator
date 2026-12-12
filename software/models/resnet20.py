"""
ResNet-20 for CIFAR-10
Architecture follows the original ResNet paper (He et al., 2016) adapted for 32x32 images.
Used as the baseline model for KAHP pruning experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic residual block with two 3x3 conv layers and a skip connection."""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out, inplace=True)
        return out


class ResNet20(nn.Module):
    """
    ResNet-20 for CIFAR-10 (32x32 input).
    
    Architecture:
        - Initial conv: 3 -> 16 channels, 3x3
        - Layer1: 3 BasicBlocks, 16 channels
        - Layer2: 3 BasicBlocks, 32 channels (stride=2)
        - Layer3: 3 BasicBlocks, 64 channels (stride=2)
        - Global Average Pooling -> FC(64, 10)
    
    Total: 20 layers (1 + 2*3 + 2*3 + 2*3 + 1 = 20)
    ~0.27M parameters
    """

    def __init__(self, num_classes=10, depth=20):
        super(ResNet20, self).__init__()
        assert (depth - 2) % 6 == 0, "CIFAR ResNet depth is 6n + 2"
        n = (depth - 2) // 6                              # blocks per stage: 3 for ResNet-20, 9 for ResNet-56
        self.in_channels = 16

        # Initial convolution
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # Residual layers
        self.layer1 = self._make_layer(16, n, stride=1)   # 32x32
        self.layer2 = self._make_layer(32, n, stride=2)   # 16x16
        self.layer3 = self._make_layer(64, n, stride=2)   # 8x8

        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

        # Weight initialization
        self._initialize_weights()

    def _make_layer(self, out_channels, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = []
        layers.append(BasicBlock(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet20(num_classes=10):
    """Convenience constructor for ResNet-20."""
    return ResNet20(num_classes=num_classes)


def resnet56(num_classes=10):
    """ResNet-56 for CIFAR-10: the same network with 9 blocks per stage (second network, plan Phase R8)."""
    return ResNet20(num_classes=num_classes, depth=56)


def build_model(name='resnet20', num_classes=10):
    return {'resnet20': resnet20, 'resnet56': resnet56}[name](num_classes=num_classes)


if __name__ == "__main__":
    # Quick test
    model = resnet20()
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    print(f"ResNet-20 created successfully")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {y.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    conv_params = sum(p.numel() for name, p in model.named_parameters() if 'conv' in name)
    print(f"  Conv parameters:  {conv_params:,}")
