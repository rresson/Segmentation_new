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
        *,
        detail_source: str = "fusion1",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.decode_head = decode_head
        if detail_source not in ("fusion1", "fusion3"):
            raise ValueError("detail_source must be fusion1 or fusion3")
        self.detail_source = detail_source

    def forward(self, x: Tensor, *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        frozen = not any(
            parameter.requires_grad
            for parameter in self.backbone.parameters()
        )

        # 全部冻结时关闭 backbone 的梯度记录。
        # 部分微调时保留完整梯度路径。
        with torch.no_grad() if frozen else nullcontext():
            s4, f1, f2, f3 = self.backbone(x, return_s4_fusions=True)
        detail = f3 if self.detail_source == "fusion3" else f1
        return self.decode_head((s4, detail, f2, f3), return_aux=return_aux)


def build_model(cfg: Config, *, initialize_stem: bool | None = None) -> Segmentor:
    if cfg.backbone_name != "seaformer" or cfg.head_name != "lr_aspp_s4_f1_f2":
        raise ValueError("This project supports only seaformer + lr_aspp_s4_f1_f2")
    if initialize_stem is None:
        initialize_stem = cfg.stem_pretrained and not (
            cfg.resume or cfg.backbone_checkpoint or cfg.model_checkpoint
        )
    backbone = SeaFormerBackbone(
        pretrained_stem=bool(initialize_stem), attention=cfg.seaformer_attention,
        depths=cfg.seaformer_depths, use_learnable_squeeze=cfg.seaformer_learnable_squeeze,
    )
    head = LRASPPHead(backbone.out_channels[2], cfg.num_classes, cfg.head_width,
                      cfg.head_refine_channels, spatial_attention=cfg.spatial_attention,
                      high_classifier_first=cfg.high_classifier_first,
                      semantic_guidance=cfg.semantic_guidance)
    return Segmentor(backbone, head, detail_source=cfg.detail_source)
