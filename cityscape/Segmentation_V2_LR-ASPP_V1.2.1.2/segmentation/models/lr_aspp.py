"""LR-ASPP with semantic gating of S4 and spatially attended F1 + F2 residuals."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LRASPPHead(nn.Module):
    """接收 V2 的 (S4, F1, F2, F3)，返回 stride-4 logits 和可选的高路 logits。"""

    def __init__(self, in_channels: int, num_classes: int, width: int = 168,
                 refine_channels: int = 552, *, spatial_attention: bool = True,
                 high_classifier_first: bool = True, semantic_guidance: bool = True,
                 s4_channels: int = 24):
        super().__init__()
        if width <= 0 or refine_channels < 0:
            raise ValueError("width must be positive; head_refine_channels must be nonnegative")
        # 两个分类器保留偏置。P1、P2 与语义门均为独立无偏置投影。
        params = (2 * in_channels + 2 + num_classes) * width + (s4_channels + 2) * num_classes
        params += 2 * in_channels * s4_channels
        if spatial_attention:
            params += 2 * 3 * 3
        if semantic_guidance:
            params += in_channels * s4_channels
        if refine_channels:
            params += (2 * width + 13) * refine_channels + 2 * width
        if params > 255_000:
            raise ValueError(f"LR-ASPP would have {params:,} parameters, exceeding 255,000")
        # V2 的最终融合 f3 是 stride 8。只在 head 内构造 stride-16 表示。
        self.high_pool = nn.AvgPool2d(2, stride=2, ceil_mode=True, count_include_pad=False)
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(nn.Conv2d(in_channels, width, 1, bias=False), nn.Sigmoid())
        self.f1_proj = nn.Conv2d(in_channels, s4_channels, 1, bias=False)
        self.f2_proj = nn.Conv2d(in_channels, s4_channels, 1, bias=False)
        self.low_classifier = nn.Conv2d(s4_channels, num_classes, 1)
        self.high_classifier = nn.Conv2d(width, num_classes, 1)
        self.high_classifier_first = high_classifier_first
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
        self.spatial_attention = None
        if spatial_attention:
            self.spatial_attention = nn.Conv2d(2, 1, 3, padding=1, bias=False)
            nn.init.zeros_(self.spatial_attention.weight)
        self.semantic_guidance = None
        if semantic_guidance:
            self.semantic_guidance = nn.Conv2d(in_channels, s4_channels, 1, bias=False)
            nn.init.zeros_(self.semantic_guidance.weight)

    def _fuse_detail(self, s4: Tensor, f1: Tensor, f2: Tensor, high: Tensor) -> Tensor:
        """D = S4 * Ah + Up(P1(F1 * As) + P2(F2))."""
        size = s4.shape[-2:]
        if self.semantic_guidance is not None:
            # 先在 H 的分辨率做 2σ，再插值门值。零初始化时 S4 不受衰减。
            gate = 2 * self.semantic_guidance(high).sigmoid()
            s4 = s4 * F.interpolate(gate, size=size, mode="bilinear", align_corners=False)
        if self.spatial_attention is not None:
            summary = torch.cat((f1.mean(1, keepdim=True), f1.amax(1, keepdim=True)), dim=1)
            f1 = f1 * (2 * self.spatial_attention(summary).sigmoid())
        # F1、F2 同为 stride 8。先相加再按 S4 实际尺寸插值，兼容奇数边长。
        residual = self.f1_proj(f1) + self.f2_proj(f2)
        return s4 + F.interpolate(residual, size=size, mode="bilinear", align_corners=False)

    def forward(self, features: Sequence[Tensor], *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        s4, f1, f2, f3 = features
        high = self.high_pool(f3)
        h, w = high.shape[-2:]
        # 图 10 的 49×49 核，在小 crop 上按轴截到实际特征尺寸。
        context = F.avg_pool2d(high, kernel_size=(min(49, h), min(49, w)), stride=(16, 20))
        gate = F.interpolate(self.gate(context), size=(h, w), mode="bilinear", align_corners=False)
        semantic = self.project(high)
        if self.refine is not None:
            semantic = F.relu(semantic + self.refine(semantic))
        gated = semantic * gate
        size = s4.shape[-2:]
        # 默认顺序下主输出和辅助监督复用同一次高路分类。
        aux_logits = self.high_classifier(gated) if self.high_classifier_first or return_aux else None
        if self.high_classifier_first:
            high_logits = F.interpolate(aux_logits, size=size,
                                        mode="bilinear", align_corners=False)
        else:
            upsampled = F.interpolate(gated, size=size, mode="bilinear", align_corners=False)
            high_logits = self.high_classifier(upsampled)

        detail = self._fuse_detail(s4, f1, f2, high)
        output = self.low_classifier(detail) + high_logits
        return (output, aux_logits) if return_aux else output
