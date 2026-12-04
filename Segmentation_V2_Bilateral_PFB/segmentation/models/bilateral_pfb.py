"""Single-stage bilateral attention decoder for the V2 fusion3 feature map."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class BatchNorm2d(nn.BatchNorm2d):
    """Use running statistics when a training batch has only one value per channel."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.numel() == x.size(1):
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, eps=self.eps,
            )
        return super().forward(x)


def pointwise(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SpatialAttention(nn.Module):
    """Infer one spatial mask, then broadcast it over the original channels."""

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = pointwise(channels, max(1, channels // 4))
        self.mask = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=False),
            BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.reduce(x)
        spatial = torch.cat((reduced.amax(dim=1, keepdim=True),
                             reduced.mean(dim=1, keepdim=True)), dim=1)
        return x * self.mask(spatial)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.mask = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=False),
            BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.mask(x)


class ContextInvertedResidual(nn.Module):
    """Stride-1 inverted residual with a linear projection back to the input width."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = 4 * channels
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            BatchNorm2d(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.transform(x)


class BilateralPFBHead(nn.Module):
    """Refine local and pooled views of Fusion 3 and return stride-8 class logits."""

    def __init__(self, in_channels: int = 64, num_classes: int = 150, context_ir_blocks: int = 1):
        super().__init__()
        if type(context_ir_blocks) is not int or context_ir_blocks not in (0, 1, 2):
            raise ValueError("context_ir_blocks must be 0, 1, or 2")
        self.in_channels = in_channels
        width = 32
        self.spatial_attention = SpatialAttention(in_channels)
        self.local_project = pointwise(in_channels, width)
        self.context_pool = nn.AvgPool2d(4, stride=4, ceil_mode=True, count_include_pad=False)
        self.context_ir = nn.Sequential(*(ContextInvertedResidual(in_channels)
                                          for _ in range(context_ir_blocks)))
        self.channel_attention = ChannelAttention(in_channels)
        self.context_project = pointwise(in_channels, width)
        self.smooth = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.fuse = pointwise(2 * width, width)
        self.classifier = nn.Conv2d(width, num_classes, 1)

    def forward(self, fusion3: Tensor, context3: Tensor | None = None) -> Tensor:
        if not isinstance(fusion3, Tensor) or fusion3.ndim != 4 or fusion3.shape[1] != self.in_channels:
            raise ValueError(f"Expected a single Fusion 3 tensor [B, {self.in_channels}, H, W]")
        if context3 is None:
            context3 = self.context_pool(fusion3)
        else:
            h, w = fusion3.shape[-2:]
            expected = (fusion3.size(0), self.in_channels, (h + 3) // 4, (w + 3) // 4)
            if not isinstance(context3, Tensor) or context3.shape != expected:
                raise ValueError(f"Expected V2 context3 with shape {expected}")
        local = self.local_project(self.spatial_attention(fusion3))
        context = self.context_ir(context3)
        context = self.context_project(self.channel_attention(context))
        upsampled = F.interpolate(context, size=local.shape[-2:], mode="nearest")
        fused = self.fuse(torch.cat((local, self.smooth(upsampled)), dim=1))
        return self.classifier(fused)
