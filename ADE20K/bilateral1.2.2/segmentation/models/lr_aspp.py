"""LR-ASPP with bilateral spatial attention on the stride-4 detail skip."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class DetailSpatialAttention(nn.Module):
    def __init__(self, channels: int, reduced_channels: int):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU(inplace=True),
        )
        self.mask = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=False),
            nn.BatchNorm2d(1),
        )
        # A zero pre-sigmoid score gives a unit multiplier in both train and eval.
        nn.init.zeros_(self.mask[1].weight)
        nn.init.zeros_(self.mask[1].bias)

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.reduce(x)
        summary = torch.cat((reduced.amax(dim=1, keepdim=True),
                             reduced.mean(dim=1, keepdim=True)), dim=1)
        return x * (2 * self.mask(summary).sigmoid())


class LRASPPHead(nn.Module):
    """接收 stride-4 stem 特征与最终融合特征，输出 stride-4 类别 logits。"""

    def __init__(self, in_channels: int, num_classes: int, width: int = 168,
                 refine_channels: int = 544, *, low_channels: int = 24):
        super().__init__()
        if width <= 0 or refine_channels < 0:
            raise ValueError("width must be positive; head_refine_channels must be nonnegative")
        # 两路分类器含 bias；其余卷积无 bias，BN 有 scale 和 offset。
        params = (2 * in_channels + 2 + num_classes) * width + (low_channels + 2) * num_classes
        reduced_channels = max(1, low_channels // 4)
        params += (low_channels + 2) * reduced_channels + 2 * 3 * 3 + 2
        if refine_channels:
            params += (2 * width + 13) * refine_channels + 2 * width
        if params > 250_000:
            raise ValueError(f"LR-ASPP would have {params:,} parameters, exceeding 250,000")
        # V2 的最终融合 f3 是 stride 8。只在 head 内构造 stride-16 表示。
        self.high_pool = nn.AvgPool2d(2, stride=2, ceil_mode=True, count_include_pad=False)
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(nn.Conv2d(in_channels, width, 1, bias=False), nn.Sigmoid())
        self.low_classifier = nn.Conv2d(low_channels, num_classes, 1)
        self.high_classifier = nn.Conv2d(width, num_classes, 1)
        self.refine = None
        if refine_channels:
            self.refine = nn.Sequential(
                nn.Conv2d(width, refine_channels, 1, bias=False),
                nn.BatchNorm2d(refine_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(refine_channels, refine_channels, 3, padding=1,
                          groups=refine_channels, bias=False),
                nn.BatchNorm2d(refine_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(refine_channels, width, 1, bias=False),
                nn.BatchNorm2d(width),
            )

        self.low_attention = DetailSpatialAttention(low_channels, reduced_channels)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        low, fused = features
        high = self.high_pool(fused)
        h, w = high.shape[-2:]
        # 图 10 的 49×49 核，在小 crop 上按轴截到实际特征尺寸。
        context = F.avg_pool2d(high, kernel_size=(min(49, h), min(49, w)), stride=(16, 20))
        gate = F.interpolate(self.gate(context), size=(h, w), mode="bilinear", align_corners=False)
        semantic = self.project(high)
        if self.refine is not None:
            semantic = F.relu(semantic + self.refine(semantic))
        gated = semantic * gate
        semantic_logits = self.high_classifier(gated)
        upsampled = F.interpolate(semantic_logits, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.low_classifier(self.low_attention(low)) + upsampled
