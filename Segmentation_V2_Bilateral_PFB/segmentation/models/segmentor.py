"""组合 CNN 和分割头，保持原训练和统计接口。"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ..config import Config
from .bilateral_pfb import BilateralPFBHead
from .seaformer import SeaFormerBackbone


class Segmentor(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        decode_head: nn.Module,
        context_source: str = "pooled-fusion3",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.decode_head = decode_head
        if context_source not in ("pooled-fusion3", "context3"):
            raise ValueError("context_source must be pooled-fusion3 or context3")
        self.context_source = context_source

    def forward(self, x: Tensor) -> Tensor:
        frozen = not any(
            parameter.requires_grad
            for parameter in self.backbone.parameters()
        )

        # 全部冻结时关闭 backbone 的梯度记录。
        # 部分微调时保留完整梯度路径。
        with torch.no_grad() if frozen else nullcontext():
            if self.context_source == "context3":
                fusion3, _, context3 = self.backbone(x, return_context_pyramid=True)
                head_inputs = (fusion3, context3)
            else:
                _, _, fusion3, _ = self.backbone(x)
                head_inputs = (fusion3,)
        return self.decode_head(*head_inputs)


def build_model(cfg: Config, *, initialize_stem: bool | None = None) -> Segmentor:
    if cfg.backbone_name != "seaformer" or cfg.head_name != "bilateral_pfb":
        raise ValueError("This project supports only seaformer + bilateral_pfb")
    if initialize_stem is None:
        initialize_stem = cfg.stem_pretrained and not (
            cfg.resume or cfg.backbone_checkpoint or cfg.model_checkpoint
        )
    backbone = SeaFormerBackbone(
        pretrained_stem=bool(initialize_stem), attention=cfg.seaformer_attention,
        depths=cfg.seaformer_depths, use_learnable_squeeze=cfg.seaformer_learnable_squeeze,
    )
    head = BilateralPFBHead(
        in_channels=backbone.out_channels[2], num_classes=cfg.num_classes,
        context_ir_blocks=cfg.context_ir_blocks,
    )
    return Segmentor(backbone, head, context_source=cfg.context_source)
