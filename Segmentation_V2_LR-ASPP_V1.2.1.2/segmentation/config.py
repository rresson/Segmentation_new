"""集中配置：默认 V2 SeaFormer backbone 与 LR-ASPP 分割头。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Literal

from .utils import resolve_path


# 同一个训练器也用于单阶段入口；只有 pipeline 默认使用完整训练预算。
SINGLE_STAGE_DEFAULTS = dict(epochs=5, max_train_samples=1000, max_val_samples=200,
                             early_stopping_patience=0)
PIPELINE_DEFAULTS = dict(epochs=100, max_train_samples=0, max_val_samples=0,
                         early_stopping_patience=10)
HEAD_DEFAULTS = dict(detail_source="fusion1", spatial_attention=True, high_classifier_first=True,
                     semantic_guidance=True)


@dataclass
class Config:
    # pretrain：V2 SeaFormer 与 LR-ASPP 联合训练。
    # head：冻结 CNN，只训练所选分割头。
    # custom：使用下面设置的训练范围。
    mode: Literal["pretrain", "head", "custom"] = "custom"

    data_root: str = "ADEChallengeData2016"
    output_root: str = "runs/ade20k_lr_aspp_v1_2_1_guided"
    output_dir: str = ""
    run_name: str = ""  # 空值自动分配 runN；pipeline 根据 backbone 绑定实验。

    # 空路径：新实验，stem 默认 ImageNet 初始化，其他模块随机初始化。
    backbone_checkpoint: str = ""
    model_checkpoint: str = ""  # 初始化完整模型；单独训练 backbone 时保留已训练 head。
    checkpoint_prefix: str = ""
    resume: str = ""
    allow_random_backbone: bool = True

    backbone_name: Literal["seaformer"] = "seaformer"
    head_name: Literal["lr_aspp_v1_2_1_guided"] = "lr_aspp_v1_2_1_guided"

    stem_pretrained: bool = True
    seaformer_attention: Literal["original", "multiscale", "lepe"] = "original"
    seaformer_depths: tuple[int, int, int] = (2, 2, 2)
    seaformer_learnable_squeeze: bool = True

    # stride-16 语义分支的投影宽度。
    head_width: int | None = 168

    trainable_prefixes: tuple[str, ...] = (
           "backbone",
        "decode_head",
    )



    num_classes: int = 150
    ignore_index: int = 255

    # None 继承入口或续训 checkpoint 的预算，显式值优先。
    epochs: int | None = None
    # 命令行续训时，省略的两项暂设为 None，由训练器读取已保存的值。
    batch_size: int | None = 8
    num_workers: int | None = 2

    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    min_lr: float = 1e-6

    crop_size: int = 256
    scale_range: tuple[float, float] = (0.5, 2.0)
    val_short_side: int = 256
    val_max_side: int = 512

    # 0 表示使用全部样本。
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)

    save_every: int = 5
    amp: bool = True
    seed: int = 42
    device: str = "auto"
    early_stopping_patience: int | None = None
    head_refine_channels: int | None = 552  # 0 可恢复原版 LR-ASPP 计算路径
    detail_source: Literal["fusion1", "fusion3"] | None = None
    spatial_attention: bool | None = None
    high_classifier_first: bool | None = None
    semantic_guidance: bool | None = None
    aux_loss_weight: float | None = None  # 新实验 0.1；续训继承 checkpoint。

    def __post_init__(self):
        if not self.resume:
            for name, default in HEAD_DEFAULTS.items():
                if getattr(self, name) is None:
                    setattr(self, name, default)


def with_training_defaults(config: Config, defaults: dict) -> Config:
    """只补齐训练预算，各阶段独立选择 backbone、head 和训练范围。"""
    inherited = {
        name: defaults.get(name, fallback)
        for name, fallback in SINGLE_STAGE_DEFAULTS.items()
        if getattr(config, name) is None
    }
    return replace(config, **inherited)


def prepare_config(config: Config, *, training_defaults: dict = SINGLE_STAGE_DEFAULTS) -> Config:
    """生成实际配置，不修改调用者传入的对象。"""
    cfg = with_training_defaults(config, training_defaults)
    if cfg.head_width is None:
        cfg.head_width = training_defaults.get("head_width", 128 if cfg.resume else 168)
    if cfg.head_refine_channels is None:
        cfg.head_refine_channels = training_defaults.get("head_refine_channels", 0 if cfg.resume else 552)
    if cfg.resume:
        for name, default in HEAD_DEFAULTS.items():
            if getattr(cfg, name) is None:
                setattr(cfg, name, training_defaults.get(name, default))
    if cfg.detail_source not in ("fusion1", "fusion3"):
        raise ValueError("detail_source must be fusion1 or fusion3")
    if any(type(getattr(cfg, name)) is not bool for name in
           ("spatial_attention", "high_classifier_first", "semantic_guidance")):
        raise ValueError("spatial_attention, high_classifier_first and semantic_guidance must be booleans")
    weight = cfg.aux_loss_weight
    if weight is None:
        weight = training_defaults.get("aux_loss_weight", 0.1) if cfg.resume else 0.1
    if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
        raise ValueError("aux_loss_weight must be a finite nonnegative number")
    cfg.aux_loss_weight = float(weight)

    if cfg.run_name and re.fullmatch(r"run[1-9][0-9]*", cfg.run_name) is None:
        raise ValueError("run_name must be empty or run followed by a positive integer")
    if cfg.backbone_checkpoint and cfg.model_checkpoint:
        raise ValueError("Choose backbone_checkpoint OR model_checkpoint")

    if cfg.backbone_name != "seaformer" or cfg.head_name != "lr_aspp_v1_2_1_guided":
        raise ValueError("This project supports only seaformer + lr_aspp_v1_2_1_guided")

    if cfg.mode not in ("pretrain", "head", "custom"):
        raise ValueError(
            "mode must be pretrain, head or custom"
        )

    if cfg.mode == "pretrain":
        cfg.trainable_prefixes = (
            "backbone",
            "decode_head",
        )
        cfg.allow_random_backbone = True

    elif cfg.mode == "head":
        cfg.trainable_prefixes = ("decode_head",)
        cfg.allow_random_backbone = False

    if cfg.seaformer_attention not in ("original", "multiscale", "lepe"):
        raise ValueError("Unknown seaformer_attention")
    if tuple(cfg.seaformer_depths) != (2, 2, 2):
        raise ValueError("seaformer_depths must be (2, 2, 2) to match segmentation_V2")

    cfg.data_root = str(resolve_path(cfg.data_root))
    cfg.output_root = str(resolve_path(cfg.output_root))

    cfg.output_dir = str(
        resolve_path(cfg.output_dir)
        if cfg.output_dir
        else resolve_path(cfg.output_root) / cfg.mode
    )

    if cfg.backbone_checkpoint:
        cfg.backbone_checkpoint = str(
            resolve_path(cfg.backbone_checkpoint)
        )

    if cfg.resume:
        cfg.resume = str(resolve_path(cfg.resume))

    if cfg.model_checkpoint:
        cfg.model_checkpoint = str(resolve_path(cfg.model_checkpoint))

    if (
        cfg.epochs < 1
        or cfg.save_every < 1
        or cfg.batch_size < 1
    ):
        raise ValueError(
            "epochs、save_every、batch_size must be positive"
        )

    if (
        cfg.num_workers < 0
        or min(
            cfg.max_train_samples,
            cfg.max_val_samples,
        ) < 0
    ):
        raise ValueError(
            "num_workers and sample limits cannot be negative"
        )

    if type(cfg.early_stopping_patience) is not int or cfg.early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be a nonnegative integer (0 disables early stopping)")

    if (
        cfg.crop_size < 32
        or cfg.val_short_side < 32
        or cfg.val_max_side < cfg.val_short_side
    ):
        raise ValueError(
            "crop_size/val_short_side must be at least 32; "
            "val_max_side must be >= val_short_side"
        )

    if not 0 < cfg.scale_range[0] <= cfg.scale_range[1]:
        raise ValueError(
            "scale_range must satisfy 0 < minimum <= maximum"
        )

    if cfg.num_classes != 150 or cfg.ignore_index != 255:
        raise ValueError(
            "ADE20K requires num_classes=150 and ignore_index=255"
        )

    if (
        len(cfg.mean) != 3
        or len(cfg.std) != 3
        or any(value <= 0 for value in cfg.std)
    ):
        raise ValueError(
            "mean/std must have three values; std must be positive"
        )

    if cfg.head_width < 8 or cfg.head_width % 8:
        raise ValueError(
            "head_width must be a positive multiple of 8"
        )

    if (
        not 0 <= cfg.min_lr <= cfg.learning_rate
        or cfg.learning_rate <= 0
        or cfg.weight_decay < 0
    ):
        raise ValueError(
            "Invalid learning rate or weight_decay"
        )

    return cfg
