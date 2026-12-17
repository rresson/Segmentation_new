"""组合 CNN 和分割头，保持原训练和统计接口。"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ..config import Config
from .lr_aspp import LRASPPHead
from .seaformer import SeaFormerBackbone


class Segmentor(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        decode_head: nn.Module,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.decode_head = decode_head

    def forward(self, x: Tensor, *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        frozen = not any(
            parameter.requires_grad
            for parameter in self.backbone.parameters()
        )

        # 全部冻结时关闭 backbone 的梯度记录。
        # 部分微调时保留完整梯度路径。
        with torch.no_grad() if frozen else nullcontext():
            low, _, f3 = self.backbone(x, return_pyramid=True)
        if return_aux:
            return self.decode_head((low, f3), return_aux=True)
        return self.decode_head((low, f3))


def build_model(cfg: Config, *, initialize_stem: bool | None = None) -> Segmentor:
    if cfg.backbone_name != "seaformer" or cfg.head_name != "lr_aspp_semantic_gate_v1_2_3":
        raise ValueError("This project supports only seaformer + lr_aspp_semantic_gate_v1_2_3")
    if initialize_stem is None:
        initialize_stem = cfg.stem_pretrained and not (
            cfg.resume or cfg.backbone_checkpoint or cfg.model_checkpoint
        )
    backbone = SeaFormerBackbone(
        pretrained_stem=bool(initialize_stem), attention=cfg.seaformer_attention,
        depths=cfg.seaformer_depths, use_learnable_squeeze=cfg.seaformer_learnable_squeeze,
    )
    # The V2 MobileNetV2 stem exposes a 24-channel stride-4 feature.
    head = LRASPPHead(backbone.out_channels[2], cfg.num_classes, cfg.head_width,
                      cfg.head_refine_channels, low_channels=24,
                      semantic_gate=cfg.semantic_gate, local_attention=cfg.local_attention)
    return Segmentor(backbone, head)
