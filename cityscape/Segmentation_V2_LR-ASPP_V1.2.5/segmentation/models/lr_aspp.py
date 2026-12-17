"""LR-ASPP with channel-wise residual weights for Fusion2 and Fusion3."""
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ChannelResidualFusion(nn.Module):
    """每个通道独立学习两路残差的系数，所有样本和空间位置共享。"""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, skip: Tensor, f2: Tensor, f3: Tensor) -> Tensor:
        if skip.shape != f2.shape or skip.shape != f3.shape:
            raise ValueError("Fusion features must have identical shapes")
        # 混合精度下按特征精度做乘加，优化器仍更新原始参数。
        return skip + self.alpha.to(f2.dtype) * f2 + self.beta.to(f3.dtype) * f3


class LRASPPHead(nn.Module):
    """接收 V2 同分辨率的 (fusion1, fusion2, fusion3)，输出步幅 8 的类别分数。"""

    def __init__(self, in_channels: int, num_classes: int, width: int = 168,
                 refine_channels: int = 552, *, spatial_attention: bool = True,
                 high_classifier_first: bool = True, detail_source: str = "fusion1"):
        super().__init__()
        if detail_source not in ("fusion1", "fusion3"):
            raise ValueError("detail_source must be fusion1 or fusion3")
        self.detail_source = detail_source
        if width <= 0 or refine_channels < 0:
            raise ValueError("width must be positive; head_refine_channels must be nonnegative")
        # 参数预算包含两组逐通道融合权重和可选的空间注意力。
        params = (2 * in_channels + 2 + num_classes) * width + (in_channels + 1) * num_classes
        params += 2 * in_channels
        if spatial_attention:
            params += 2 * 3 * 3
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
        self.low_classifier = nn.Conv2d(in_channels, num_classes, 1)
        self.high_classifier = nn.Conv2d(width, num_classes, 1, bias=False)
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

        self.detail_fusion = ChannelResidualFusion(in_channels)

    def forward(self, features: Sequence[Tensor], *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        f1, f2, f3 = features
        skip = f1 if self.detail_source == "fusion1" else f3
        low = self.detail_fusion(skip, f2, f3)

        high = self.high_pool(f3)
        h, w = high.shape[-2:]
        # 图 10 的 49×49 核，在小 crop 上按轴截到实际特征尺寸。
        context = F.avg_pool2d(high, kernel_size=(min(49, h), min(49, w)), stride=(16, 20))
        gate = F.interpolate(self.gate(context), size=(h, w), mode="bilinear", align_corners=False)
        semantic = self.project(high)
        if self.refine is not None:
            semantic = F.relu(semantic + self.refine(semantic))
        gated = semantic * gate
        size = low.shape[-2:]
        native_logits = None
        if self.high_classifier_first:
            native_logits = self.high_classifier(gated)
            high_logits = F.interpolate(native_logits, size=size, mode="bilinear", align_corners=False)
        else:
            upsampled = F.interpolate(gated, size=size, mode="bilinear", align_corners=False)
            high_logits = self.high_classifier(upsampled)

        if self.spatial_attention is not None:
            summary = torch.cat((low.mean(dim=1, keepdim=True), low.amax(dim=1, keepdim=True)), dim=1)
            # 零初始化时乘数恰为 1；训练可在每个位置增强或抑制细节特征。
            low = low * (2 * self.spatial_attention(summary).sigmoid())
        logits = self.low_classifier(low) + high_logits
        if return_aux:
            # 默认复用高路分类结果。仅在先插值后分类的对照模式下补算 stride-16 分数。
            if native_logits is None:
                native_logits = self.high_classifier(gated)
            return logits, native_logits
        return logits
