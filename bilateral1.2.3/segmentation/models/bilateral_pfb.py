"""Two-stage V2 bilateral decoder with LR-ASPP gating at the final fusion."""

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


def conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SpatialAttention(nn.Module):
    """Infer one spatial mask, then broadcast it over the original channels."""

    def __init__(self, channels: int):
        super().__init__()
        self.reduce = conv_bn_relu(channels, max(1, channels // 4))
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

    def __init__(self, channels: int, hidden: int):
        super().__init__()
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


class BilateralFusion(nn.Module):
    """Gate the local map spatially and the deep map channel-wise before pooling fusion."""

    def __init__(self, local_channels: int, deep_channels: int, width: int,
                 *, gate_after_projection: bool = False):
        super().__init__()
        self.spatial_attention = SpatialAttention(local_channels)
        self.local_project = conv_bn_relu(local_channels, width, 3)
        if gate_after_projection:
            self.channel_attention = None
            self.projected_gate = nn.Conv2d(deep_channels, width, 1, bias=True)
        else:
            self.channel_attention = ChannelAttention(deep_channels)
            self.projected_gate = None
        self.context_project = conv_bn_relu(deep_channels, width)
        self.smooth = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False)
        self.fuse = conv_bn_relu(2 * width, width)

    def forward(self, local_feature: Tensor, deep: Tensor) -> Tensor:
        local = self.local_project(self.spatial_attention(local_feature))
        if self.projected_gate is None:
            context = self.context_project(self.channel_attention(deep))
        else:
            height, width = deep.shape[-2:]
            # LR-ASPP uses a 49x49 window clipped to the semantic map on each axis.
            pooled = F.avg_pool2d(deep, (min(49, height), min(49, width)), stride=(16, 20))
            gate = self.projected_gate(pooled).sigmoid()
            if gate.shape[-2:] != (1, 1):
                gate = F.interpolate(gate, size=(height, width), mode="bilinear", align_corners=False)
            context = self.context_project(deep) * gate
        context = F.interpolate(context, size=local.shape[-2:], mode="nearest")
        return self.fuse(torch.cat((local, self.smooth(context)), dim=1))


class BilateralPFBHead(nn.Module):
    """Fuse OS32 → OS16 → OS8 and return one tensor of class logits."""

    def __init__(self, in_channels: int = 64, num_classes: int = 150, context_ir_blocks: int = 1):
        super().__init__()
        if type(context_ir_blocks) is not int or context_ir_blocks not in (0, 1, 2):
            raise ValueError("context_ir_blocks must be 0, 1, or 2")
        self.in_channels = in_channels
        self.context_pool = nn.AvgPool2d(4, stride=4, ceil_mode=True, count_include_pad=False)
        # Keep the total expansion width fixed for the one- and two-block variants.
        hidden = 4 * in_channels // max(1, context_ir_blocks)
        self.context_ir = nn.Sequential(*(
            ContextInvertedResidual(in_channels, hidden) for _ in range(context_ir_blocks)
        ))
        self.deep_project = conv_bn_relu(in_channels, 96, 3)
        self.stage16 = BilateralFusion(in_channels, 96, 64)
        self.refine16 = conv_bn_relu(64, 64, 3)
        self.stage8 = BilateralFusion(in_channels, 64, 48, gate_after_projection=True)
        self.classifier = nn.Conv2d(48, num_classes, 1)

    def forward(self, fusion3: Tensor, context2: Tensor, context3: Tensor | None = None) -> Tensor:
        if not isinstance(fusion3, Tensor) or fusion3.ndim != 4 or fusion3.size(1) != self.in_channels:
            raise ValueError(f"Expected Fusion 3 with shape [B, {self.in_channels}, H, W]")
        b, c, h, w = fusion3.shape
        expected_mid = (b, c, (h + 1) // 2, (w + 1) // 2)
        if not isinstance(context2, Tensor) or context2.shape != expected_mid:
            raise ValueError(f"Expected V2 context2 with shape {expected_mid}")
        if context3 is None:
            context3 = self.context_pool(fusion3)
        expected_deep = (b, c, (h + 3) // 4, (w + 3) // 4)
        if not isinstance(context3, Tensor) or context3.shape != expected_deep:
            raise ValueError(f"Expected V2 context3 with shape {expected_deep}")
        deep = self.deep_project(self.context_ir(context3))
        middle = self.refine16(self.stage16(context2, deep))
        return self.classifier(self.stage8(fusion3, middle))
