"""组合 CNN 和分割头，保持原训练和统计接口。"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ..config import Config
from .pp_liteseg import PPLiteSegHead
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

    def forward(self, x: Tensor) -> Tensor:
        frozen = not any(
            parameter.requires_grad
            for parameter in self.backbone.parameters()
        )

        # 全部冻结时关闭 backbone 的梯度记录。
        # 部分微调时保留完整梯度路径。
        with torch.no_grad() if frozen else nullcontext():
            features = self.backbone(x, return_context_pyramid=True)
        return self.decode_head(features)


def build_model(cfg: Config, *, initialize_stem: bool | None = None) -> Segmentor:
    if cfg.backbone_name != "seaformer" or cfg.head_name != "pp_liteseg":
        raise ValueError("This project supports only seaformer + pp_liteseg")
    if initialize_stem is None:
        initialize_stem = cfg.stem_pretrained and not (
            cfg.resume or cfg.backbone_checkpoint or cfg.model_checkpoint
        )
    backbone = SeaFormerBackbone(
        pretrained_stem=bool(initialize_stem), attention=cfg.seaformer_attention,
        depths=cfg.seaformer_depths, use_learnable_squeeze=cfg.seaformer_learnable_squeeze,
    )
    return Segmentor(backbone, PPLiteSegHead(cfg.num_classes))
