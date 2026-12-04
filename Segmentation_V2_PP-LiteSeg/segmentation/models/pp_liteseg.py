"""PP-LiteSeg decoder for SeaFormer stride-8, stride-16 and stride-32 features."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SimplePyramidPooling(nn.Module):
    """Pool the deepest 64-channel feature at three scales and add the projected features."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList()
        for bins in (1, 2, 4):
            # The 1x1 branch has only one value per channel when training with batch size 1.
            norm = nn.GroupNorm(4, 16) if bins == 1 else nn.BatchNorm2d(16)
            self.branches.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(bins),
                nn.Conv2d(64, 16, 1, bias=False),
                norm,
                nn.ReLU(inplace=True),
            ))
        self.out = conv_bn_relu(16, 128, 3)

    def forward(self, deep: Tensor) -> Tensor:
        pooled = [
            F.interpolate(branch(deep), size=deep.shape[-2:], mode="bilinear", align_corners=False)
            for branch in self.branches
        ]
        return self.out(pooled[0] + pooled[1] + pooled[2])


class SpatialUAFM(nn.Module):
    """Spatial attention shared across channels at each decoder pixel."""

    def __init__(self, skip_channels: int, high_channels: int, out_channels: int):
        super().__init__()
        self.lateral = conv_bn_relu(skip_channels, high_channels, 3)
        self.attention = nn.Sequential(
            conv_bn_relu(4, 2, 3),
            nn.Conv2d(2, 1, 3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.out = conv_bn_relu(high_channels, out_channels, 3)

    def forward(self, skip: Tensor, high: Tensor) -> Tensor:
        low = self.lateral(skip)
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        descriptors = torch.cat((
            low.mean(dim=1, keepdim=True), low.amax(dim=1, keepdim=True),
            high.mean(dim=1, keepdim=True), high.amax(dim=1, keepdim=True),
        ), dim=1)
        alpha = self.attention(descriptors)
        return self.out(alpha * low + (1.0 - alpha) * high)


class PPLiteSegHead(nn.Module):
    """T-width flexible lightweight decoder with one stride-8 logit tensor."""

    def __init__(self, num_classes: int = 150):
        super().__init__()
        self.sppm = SimplePyramidPooling()
        self.fuse16 = SpatialUAFM(64, 128, 64)
        self.fuse8 = SpatialUAFM(64, 64, 32)
        self.classifier = nn.Sequential(
            conv_bn_relu(32, 32, 3),
            nn.Conv2d(32, num_classes, 1, bias=False),
        )

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        if len(features) != 3:
            raise ValueError("Expected three V2 features in order (fusion3, context2, context3)")
        for feature in features:
            if feature.ndim != 4 or feature.shape[1] != 64 or feature.shape[0] != features[0].shape[0]:
                raise ValueError("Each V2 feature must be N x 64 x H x W with the same batch size")
        # All three inputs have 64 channels. A channel check alone would also accept (f1, f2, f3).
        for shallow, deep in zip(features, features[1:]):
            expected = tuple((side + 1) // 2 for side in shallow.shape[-2:])
            if deep.shape[-2:] != expected:
                raise ValueError("Expected V2 spatial strides 8, 16, 32 for (fusion3, context2, context3)")
        fused8, context16, context32 = features
        deep = self.sppm(context32)
        middle = self.fuse16(context16, deep)
        return self.classifier(self.fuse8(fused8, middle))
