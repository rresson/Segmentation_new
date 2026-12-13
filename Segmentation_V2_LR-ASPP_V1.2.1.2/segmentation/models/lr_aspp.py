"""LR-ASPP with semantic-guided detail attention and shared high-level supervision."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LRASPPHead(nn.Module):
    """接收 V2 的 (detail, fusion3)，输出与 detail 空间尺寸相同的类别 logits。"""

    def __init__(self, in_channels: int, num_classes: int, width: int = 168,
                 refine_channels: int = 552, *, spatial_attention: bool = True,
                 high_classifier_first: bool = True, semantic_guidance: bool = True):
        super().__init__()
        if width <= 0 or refine_channels < 0:
            raise ValueError("width must be positive; head_refine_channels must be nonnegative")
        # 高路保留独立偏置供辅助监督使用。语义引导在 stride 16 上计算。
        params = (2 * in_channels + 2 + num_classes) * width + (in_channels + 2) * num_classes
        if spatial_attention:
            params += 2 * 3 * 3
        if semantic_guidance:
            params += in_channels * in_channels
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
        self.low_classifier = nn.Conv2d(in_channels, num_classes, 1)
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
            self.semantic_guidance = nn.Conv2d(in_channels, in_channels, 1, bias=False)
            nn.init.zeros_(self.semantic_guidance.weight)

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
        gated = semantic * gate
        size = low.shape[-2:]
        # 默认顺序下主输出和辅助监督复用同一次高路分类。
        aux_logits = self.high_classifier(gated) if self.high_classifier_first or return_aux else None
        if self.high_classifier_first:
            high_logits = F.interpolate(aux_logits, size=size,
                                        mode="bilinear", align_corners=False)
        else:
            upsampled = F.interpolate(gated, size=size, mode="bilinear", align_corners=False)
            high_logits = self.high_classifier(upsampled)

        attention_logits = None
        if self.spatial_attention is not None:
            summary = torch.cat((low.mean(dim=1, keepdim=True), low.amax(dim=1, keepdim=True)), dim=1)
            attention_logits = self.spatial_attention(summary)
        if self.semantic_guidance is not None:
            guidance = F.interpolate(self.semantic_guidance(high), size=size,
                                     mode="bilinear", align_corners=False)
            attention_logits = guidance if attention_logits is None else attention_logits + guidance
        if attention_logits is not None:
            # 先加 logits 再 sigmoid，范围保持 (0, 2)。新引导为零时保留旧空间门控。
            low = low * (2 * attention_logits.sigmoid())
        output = self.low_classifier(low) + high_logits
        return (output, aux_logits) if return_aux else output
