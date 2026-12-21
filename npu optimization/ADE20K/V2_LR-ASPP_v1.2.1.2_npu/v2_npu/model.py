"""Inference-only ADE20K V2_LR-ASPP_v1.2.1.2, compatible with Segmentation_V2_LR-ASPP_V1.2.1.2."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


VARIANT = "V2_LR-ASPP_v1.2.1.2"
NUM_CLASSES = 150


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def conv_bn(cin, cout, kernel=1, *, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    )


def mobile_conv(cin, cout, kernel, stride=1, groups=1):
    return nn.Sequential(*conv_bn(cin, cout, kernel, stride=stride, groups=groups), nn.ReLU6())


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, ratio=6):
        super().__init__()
        mid = cin * ratio
        self.skip = stride == 1 and cin == cout
        expand = [mobile_conv(cin, mid, 1)] if ratio != 1 else []
        self.conv = nn.Sequential(
            *expand, mobile_conv(mid, mid, 3, stride, mid), *conv_bn(mid, cout)
        )

    def forward(self, x):
        y = self.conv(x)
        return x + y if self.skip else y


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            mobile_conv(3, 32, 3, 2),
            InvertedResidual(32, 16, 1, 1),
            InvertedResidual(16, 24, 2),
            InvertedResidual(24, 24, 1),
            InvertedResidual(24, 32, 2),
            InvertedResidual(32, 32, 1),
            InvertedResidual(32, 32, 1),
            InvertedResidual(32, 64, 1),  # V2 keeps stride 8 here
        )

    def forward(self, x):
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index == 3:
                s4 = x
        return s4, x


class Position(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, 16))
        self.register_buffer("fixed", None, persistent=False)

    def table(self, length):
        pos = F.interpolate(self.pos_embed, size=length, mode="linear", align_corners=False)
        return pos.unsqueeze(3 if self.axis == 2 else 2)

    def forward(self, x):
        return x + (self.table(x.shape[self.axis]) if self.fixed is None else self.fixed)


class SeaAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_k, self.to_v = conv_bn(64, 64), conv_bn(64, 64), conv_bn(64, 128)
        self.score_predictor = nn.Conv2d(64, 6, 1)
        self.detail_dwconv = conv_bn(256, 256, 3, groups=256)
        self.detail_pwconv = conv_bn(256, 64)
        self.pos_emb_rowq, self.pos_emb_rowk = Position(2), Position(2)
        self.pos_emb_colq, self.pos_emb_colk = Position(3), Position(3)
        self.proj_encode_row = nn.Sequential(nn.ReLU6(), conv_bn(128, 128))
        self.proj_encode_col = nn.Sequential(nn.ReLU6(), conv_bn(128, 128))
        self.proj = conv_bn(128, 64)
        self.grouped = False

    def _weights(self, scores, axis):
        # Normalization is over space, never over Q/K/V or attention heads.
        if not self.grouped:
            return tuple(v.softmax(axis) for v in scores.chunk(3, dim=1))
        if axis == 2:
            scores = scores.transpose(2, 3).softmax(-1).transpose(2, 3)
        else:
            scores = scores.softmax(-1)
        return scores.chunk(3, dim=1)

    def _axial(self, qkv, scores, axis, pos_q, pos_k, project):
        weights = self._weights(scores, axis)
        q, k, v = [(x * w).sum(axis, keepdim=True) for x, w in zip(qkv, weights)]
        batch = q.shape[0]
        length = q.shape[5 - axis]  # collapse width for rows, height for columns
        q = pos_q(q).reshape(batch, 4, 16, length).transpose(-1, -2)
        k = pos_k(k).reshape(batch, 4, 16, length)
        values = v.reshape(batch, 4, 32, length).transpose(-1, -2)
        prob = ((q @ k) * 0.25).softmax(-1)
        return project((prob @ values).transpose(-1, -2).reshape_as(v))

    def forward(self, x):
        qkv = self.to_q(x), self.to_k(x), self.to_v(x)
        row_scores, col_scores = self.score_predictor(x).chunk(2, dim=1)
        detail = self.detail_dwconv(torch.cat(qkv, dim=1))
        detail = self.detail_pwconv(F.relu6(detail))
        row = self._axial(qkv, row_scores, 3, self.pos_emb_rowq, self.pos_emb_rowk,
                          self.proj_encode_row)
        col = self._axial(qkv, col_scores, 2, self.pos_emb_colq, self.pos_emb_colk,
                          self.proj_encode_col)
        gate = F.relu6(self.proj(row + col + qkv[2]) + 3.0) / 6.0
        return gate * detail


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(
            conv_bn(64, 128), nn.ReLU6(), conv_bn(128, 128, 3, groups=128),
            nn.ReLU6(), conv_bn(128, 64),
        )

    def forward(self, x):
        return self.ffn(x)


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = SeaAttention()
        self.ffn = FeedForward()

    def forward(self, x):
        x = x + self.attention(x)
        return x + self.ffn(x)


class Downsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            *mobile_conv(64, 128, 1), *mobile_conv(128, 128, 3, 2, 128), *conv_bn(128, 64)
        )

    def forward(self, x):
        return self.block(x)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_projection = conv_bn(64, 64)
        self.spatial_refine = nn.Sequential(
            conv_bn(64, 64, 3, groups=64), nn.ReLU6(), conv_bn(64, 64)
        )
        self.context_project = conv_bn(64, 64)
        self.context_gate = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.same_size = False

    def forward(self, spatial, context):
        spatial = self.spatial_projection(spatial)
        spatial = spatial + self.spatial_refine(spatial)
        context = self.context_project(context)
        if not self.same_size:
            context = resize(context, spatial.shape[-2:])
        return spatial + self.context_gate(context).sigmoid() * context


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Stem()
        self.context1 = nn.Sequential(Context(), Context())
        self.context2 = nn.Sequential(Context(), Context())
        self.context3 = nn.Sequential(Context(), Context())
        self.context_down1, self.context_down2 = Downsample(), Downsample()
        self.fusion1, self.fusion2, self.fusion3 = Fusion(), Fusion(), Fusion()

    def forward(self, image):
        s4, x = self.stem(image)
        c1 = self.context1(x)
        f1 = self.fusion1(x, c1)
        c2 = self.context2(self.context_down1(c1))
        f2 = self.fusion2(f1, c2)
        c3 = self.context3(self.context_down2(c2))
        f3 = self.fusion3(f2, c3)
        return s4, f1, f2, f3


class LRASPPHead(nn.Module):
    """S4 semantic gate, spatially weighted Fusion1 and projected Fusion2 residual."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(*conv_bn(64, 168), nn.ReLU())
        self.gate = nn.Sequential(nn.Conv2d(64, 168, 1, bias=False), nn.Sigmoid())
        self.refine = nn.Sequential(
            *conv_bn(168, 552), nn.ReLU(),
            *conv_bn(552, 552, 3, groups=552), nn.ReLU(),
            *conv_bn(552, 168),
        )
        self.semantic_guidance = nn.Conv2d(64, 24, 1, bias=False)
        self.spatial_attention = nn.Conv2d(2, 1, 3, padding=1, bias=False)
        self.f1_proj = nn.Conv2d(64, 24, 1, bias=False)
        self.f2_proj = nn.Conv2d(64, 24, 1, bias=False)
        self.low_classifier = nn.Conv2d(24, NUM_CLASSES, 1)
        self.high_classifier = nn.Conv2d(168, NUM_CLASSES, 1)
        self.optimized = False

    def _channel_gate(self, high):
        h, w = high.shape[-2:]
        kh, kw = min(49, h), min(49, w)
        if self.optimized and h - kh < 16 and w - kw < 20:
            # Retain the exact first window. With 256x256 input this covers
            # the 16x16 feature. The resulting 1x1 gate broadcasts directly.
            context = high[:, :, :kh, :kw].mean((2, 3), keepdim=True)
            return self.gate(context)
        # Larger inputs can produce several spatial gate values.
        context = F.avg_pool2d(high, (kh, kw), stride=(16, 20))
        return resize(self.gate(context), (h, w))

    def forward(self, s4, f1, f2, f3):
        size = s4.shape[-2:]
        ceil = not self.optimized or f3.shape[2] % 2 != 0 or f3.shape[3] % 2 != 0
        high = F.avg_pool2d(f3, 2, stride=2, ceil_mode=ceil, count_include_pad=False)
        semantic = self.project(high)
        semantic = F.relu(semantic + self.refine(semantic))
        high_scores = self.high_classifier(semantic * self._channel_gate(high))

        guide = 2 * self.semantic_guidance(high).sigmoid()
        detail = s4 * resize(guide, size)
        summary = torch.cat((f1.mean(1, keepdim=True), f1.amax(1, keepdim=True)), dim=1)
        mask = 2 * self.spatial_attention(summary).sigmoid()
        # P1 is bias-free and the scalar mask is shared across channels.
        # Compute the mask from all 64 channels even in the optimized path.
        local = self.f1_proj(f1) * mask if self.optimized else self.f1_proj(f1 * mask)
        detail = detail + resize(local + self.f2_proj(f2), size)
        return self.low_classifier(detail) + resize(high_scores, size)


class V2(nn.Module):
    """Read-only V2_LR-ASPP_v1.2.1.2. Load the full FP32 state before specializing to the input size."""

    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.decode_head = LRASPPHead()
        self.variant = VARIANT
        self.stride = 4
        self.input_size = None
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        if mode:
            raise RuntimeError("此模型仅供推理。")
        return super().train(False)

    @torch.no_grad()
    def specialize(self, size):
        """Freeze learned position tables once for the actual resized RGB tensor."""
        self.input_size = tuple(size)
        self.backbone.fusion1.same_size = True
        self.decode_head.optimized = True
        stages = self.backbone.context1, self.backbone.context2, self.backbone.context3
        for stride, stage in zip((8, 16, 32), stages):
            h, w = ((n + stride - 1) // stride for n in size)
            for block in stage:
                block.attention.grouped = True
                for pos in block.attention.modules():
                    if isinstance(pos, Position):
                        pos.fixed = pos.table(h if pos.axis == 2 else w)
        return self

    def forward(self, rgb):
        if self.input_size is not None and tuple(rgb.shape[-2:]) != self.input_size:
            raise ValueError(f"部署输入已固定为 {self.input_size}，收到 {tuple(rgb.shape[-2:])}")
        return self.decode_head(*self.backbone(rgb))
