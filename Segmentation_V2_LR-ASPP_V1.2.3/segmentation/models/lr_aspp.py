"""LR-ASPP with high-level semantic gating of the detail branch."""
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
    """接收浅层特征和 fusion3，输出浅层分辨率的类别 logits。"""

    def __init__(self, in_channels: int, num_classes: int, width: int = 168,
                 refine_channels: int = 552, *, low_channels: int = 24,
                 semantic_gate: bool = True, local_attention: bool = False):
        super().__init__()
        if width <= 0 or refine_channels < 0:
            raise ValueError("width must be positive; head_refine_channels must be nonnegative")
        reduced_channels = max(1, low_channels // 4)
        # 两路分类器含 bias。引导门控只在高层分辨率做 1×1 投影。
        params = (2 * in_channels + 2 + num_classes) * width + (low_channels + 2) * num_classes
        if semantic_gate:
            params += in_channels * low_channels
        if local_attention:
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

        self.semantic_gate = None
        if semantic_gate:
            self.semantic_gate = nn.Conv2d(in_channels, low_channels, 1, bias=False)
            nn.init.zeros_(self.semantic_gate.weight)
        self.low_attention = DetailSpatialAttention(low_channels, reduced_channels) if local_attention else None

    def forward(self, features: Sequence[Tensor], *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        low, fused = features
        high = self.high_pool(fused)
        h, w = high.shape[-2:]
        # 图 10 的 49×49 核，在小 crop 上按轴截到实际特征尺寸。
        context = F.avg_pool2d(high, kernel_size=(min(49, h), min(49, w)), stride=(16, 20))
        gate = F.interpolate(self.gate(context), size=(h, w), mode="bilinear", align_corners=False)
        semantic = self.project(high)
        if self.refine is not None:
            semantic = F.relu(semantic + self.refine(semantic))
        high_logits = self.high_classifier(semantic * gate)
        detail = self.low_attention(low) if self.low_attention is not None else low
        if self.semantic_gate is not None:
            low_gate = 2 * self.semantic_gate(high).sigmoid()
            detail = detail * F.interpolate(low_gate, size=low.shape[-2:],
                                            mode="bilinear", align_corners=False)
        upsampled = F.interpolate(high_logits, size=low.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.low_classifier(detail) + upsampled
        if return_aux:
            return logits, high_logits
        return logits
