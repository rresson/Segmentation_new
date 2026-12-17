"""权重加载、独立 CNN 导出及断点续训兼容检查。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import Config, GATE_DEFAULTS
from .models.segmentor import Segmentor
from .models.seaformer import backbone_network_config


def atomic_save(
    payload: dict[str, Any],
    path: Path,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def architecture_name(cfg: Config) -> str:
    return "UploadedMobileV2SeaFormer_v1"


def export_backbone(
    model: Segmentor,
    cfg: Config,
    path: Path,
) -> None:
    atomic_save(
        {
            "state_dict": {
                name: value.detach().cpu()
                for name, value
                in model.backbone.state_dict().items()
            },
            "architecture": architecture_name(cfg),
            "out_channels": tuple(model.backbone.out_channels),
            **({
                "network_config": backbone_network_config(cfg.seaformer_attention, cfg.seaformer_learnable_squeeze),
                "seaformer_attention": cfg.seaformer_attention,
                "seaformer_depths": cfg.seaformer_depths,
                "seaformer_learnable_squeeze": cfg.seaformer_learnable_squeeze,
            } if cfg.backbone_name == "seaformer" else {}),
            "mean": cfg.mean,
            "std": cfg.std,
        },
        path,
    )


def checkpoint_state(checkpoint):
    state = checkpoint
    for key in ("model_state_dict", "model", "state_dict"):
        if key in checkpoint:
            state = checkpoint[key]
            break
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a nonempty state_dict or model/model_state_dict/state_dict container")
    return {name.removeprefix("module."): value for name, value in state.items()}


def validate_cityscapes_classes(checkpoint):
    """完整模型必须匹配 Cityscapes，选项 2 提取 backbone 时不检查原分类头。"""
    def check(classes, source):
        if classes != Config.num_classes:
            raise ValueError(
                f"Cityscapes 需要 {Config.num_classes} 类，checkpoint 的 {source} 为 {classes} 类。"
                "选项 3 和 --resume 不能跨类别加载完整模型。请用选项 2 迁移 backbone 并重新训练分割头。"
            )

    for key in ("config", "network_config", "model_config", None):
        metadata = checkpoint if key is None else checkpoint.get(key, {})
        for field in ("num_classes", "num_class"):
            if field in metadata:
                check(metadata[field], field)

    # 裸 state_dict 可能没有配置。检查各主分类器以及 PP-LiteSeg 和 V2 的顺序容器。
    state = next((checkpoint[key] for key in ("model_state_dict", "model", "state_dict")
                  if key in checkpoint), checkpoint)
    classifiers = (".classifier", ".low_classifier", ".high_classifier", ".detail_classifier",
                   ".classifier.1", ".auxiliary_head.head.4")
    for name, value in state.items():
        layer, _, param = name.rpartition(".")
        if (param in ("weight", "bias") and layer.endswith(classifiers)
                and isinstance(value, torch.Tensor) and value.ndim):
            check(value.shape[0], name)


def validate_metadata(checkpoint, cfg, *, full_model=False):
    if full_model:
        validate_cityscapes_classes(checkpoint)
    if (
        "architecture" in checkpoint
        and checkpoint["architecture"] != architecture_name(cfg)
    ):
        raise ValueError(
            "CNN checkpoint architecture does not match "
            "the current backbone."
        )

    # 完整 checkpoint 的配置位于 config 内；
    # 独立 CNN 导出文件的配置位于顶层。
    metadata = checkpoint.get("config", checkpoint)

    if cfg.backbone_name == "seaformer":
        for key in ("seaformer_attention", "seaformer_depths", "seaformer_learnable_squeeze"):
            if key in metadata and metadata[key] != getattr(cfg, key):
                raise ValueError(f"CNN checkpoint {key} differs from current model")

    if (
        "backbone_name" in metadata
        and metadata["backbone_name"] not in (
            (cfg.backbone_name, "uploaded_mobile_v2") if cfg.backbone_name == "seaformer"
            else (cfg.backbone_name,)
        )
    ):
        raise ValueError(
            "checkpoint backbone_name does not match current model"
        )

    if cfg.backbone_name == "seaformer":
        network = checkpoint.get("network_config", checkpoint.get("model_config", {}))
        if metadata.get("backbone_name") == "uploaded_mobile_v2":
            network = metadata
        expected = backbone_network_config(cfg.seaformer_attention, cfg.seaformer_learnable_squeeze)
        for key in ("dim", "key_dim", "num_heads", "attn_ratio", "pos_shape",
                    "use_learnable_squeeze", "ffn_ratio", "expansion_ratio1", "expansion_ratio2",
                    "attention_type", "fusion_type"):
            if key in network and network[key] != expected[key]:
                raise ValueError(f"CNN checkpoint {key} differs from current model")

    for key in ("mean", "std"):
        if (
            key in metadata
            and tuple(metadata[key]) != getattr(cfg, key)
        ):
            raise ValueError(
                f"{key} differs from input normalization"
            )

    if full_model:
        for key in ("backbone_name", "head_width", "num_classes"):
            if key in metadata and metadata[key] != getattr(cfg, key):
                raise ValueError(f"Full checkpoint {key} differs from current model: "
                                 f"checkpoint={metadata[key]}, selected={getattr(cfg, key)}")
        source_head = metadata.get("head_name")
        if "head_variant" in checkpoint or source_head not in (None, "lr_aspp", cfg.head_name):
            raise ValueError(f"Unsupported full checkpoint head: {checkpoint.get('head_variant', source_head)}")
        if source_head is not None and metadata.get("head_refine_channels", 0) != cfg.head_refine_channels:
            raise ValueError("Full checkpoint head_refine_channels differs from current model")
        if source_head == cfg.head_name:
            for key in GATE_DEFAULTS:
                if metadata.get(key) != getattr(cfg, key):
                    raise ValueError(f"Full checkpoint {key} differs from current model")


def load_full_model(model, checkpoint, cfg):
    validate_metadata(checkpoint, cfg, full_model=True)
    state = checkpoint_state(checkpoint)
    if checkpoint.get("config", checkpoint).get("head_name") == "lr_aspp":
        # Tagged V1.2 and original LR-ASPP trained a 64-channel fusion1 skip.
        low_weight = "decode_head.low_classifier.weight"
        target = model.decode_head.low_classifier.weight
        if low_weight not in state or state[low_weight].shape != (cfg.num_classes, 64, 1, 1):
            raise ValueError("Original LR-ASPP checkpoint must contain a 64-channel low_classifier.weight")
        new_prefixes = ("decode_head.semantic_gate.", "decode_head.low_attention.")
        if any(key.startswith(new_prefixes) for key in state):
            raise ValueError("Unexpected new gate weights in original LR-ASPP checkpoint")
        if state[low_weight].shape != target.shape:
            state[low_weight] = torch.zeros_like(target)
            print("浅层分类从 fusion1 换至 stem，原 64 通道卷积权重不匹配。"
                  "新的浅层分类卷积使用零初值，保留原类别偏置；微调请包含 decode_head.low_classifier。", flush=True)
        for key, value in model.state_dict().items():
            if key.startswith(new_prefixes):
                state[key] = value
        if model.decode_head.semantic_gate is not None:
            state["decode_head.semantic_gate.weight"] = torch.zeros_like(model.decode_head.semantic_gate.weight)
        if model.decode_head.low_attention is not None:
            for suffix in ("weight", "bias"):
                key = "decode_head.low_attention.mask.1." + suffix
                state[key] = torch.zeros_like(state[key])
    model.load_state_dict(state, strict=True)


def load_backbone(
    model: Segmentor,
    cfg: Config,
) -> None:
    if cfg.model_checkpoint:
        checkpoint = torch.load(cfg.model_checkpoint, map_location="cpu", weights_only=True)
        load_full_model(model, checkpoint, cfg)
        print(f"Full model initialized: {cfg.model_checkpoint}", flush=True)
        return
    if not cfg.backbone_checkpoint:
        if not cfg.allow_random_backbone:
            raise ValueError(
                "Please set CNN weights or run mode='pretrain'."
            )

        print(
            ("SeaFormer: ImageNet stem; context/fusion/head require training."
             if cfg.backbone_name == "seaformer" and cfg.stem_pretrained
             else "CNN weights randomly initialized."),
            flush=True,
        )
        return

    path = Path(cfg.backbone_checkpoint)

    if not path.is_file():
        raise FileNotFoundError(
            f"CNN weights not found: {path}"
        )

    checkpoint: dict[str, Any] = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    validate_metadata(checkpoint, cfg)

    state = checkpoint_state(checkpoint)

    prefix = cfg.checkpoint_prefix

    if prefix:
        state = {
            name[len(prefix):]: value
            for name, value in state.items()
            if name.startswith(prefix)
        }
    elif any(name.startswith("backbone.") for name in state):
        state = {name.removeprefix("backbone."): value for name, value in state.items()
                 if name.startswith("backbone.")}

    if not state:
        raise ValueError(
            "No CNN parameters found; check checkpoint_prefix."
        )

    # 不忽略缺失或多余的参数。
    model.backbone.load_state_dict(
        state,
        strict=True,
    )

    print(
        f"CNN weights loaded: {path}",
        flush=True,
    )


def check_resume_config(
    checkpoint: dict[str, Any],
    cfg: Config,
    trainable_names: list[str],
) -> None:
    validate_cityscapes_classes(checkpoint)
    required = {"model", "config", "optimizer", "scheduler", "scaler", "epoch",
                "trainable_names", "best_miou", "best_accuracy"}
    if checkpoint.get("config", {}).get("early_stopping_patience", 0):
        required.add("epochs_without_improvement")
    if not required.issubset(checkpoint):
        raise ValueError("resume requires a complete training checkpoint")
    if checkpoint["config"].get("head_name") != cfg.head_name or "head_variant" in checkpoint:
        raise ValueError("从原版或 V1.2 微调请用 --choice 3 --checkpoint PATH；"
                         " --resume 需要 V1.2.3 的完整训练断点。")
    if checkpoint["trainable_names"] != trainable_names:
        raise ValueError(
            "The training parameter range changed. "
            "Please start a new experiment."
        )

    previous = checkpoint["config"]

    keys = (
        "epochs",
        "early_stopping_patience",
        "num_classes",
        "mean",
        "std",
        "crop_size",
        "scale_range",
        "val_short_side",
        "val_max_side",
        "batch_size",
        "amp",
        "seed",
        "ignore_index",
        "num_workers",
        "learning_rate",
        "weight_decay",
        "min_lr",
        "aux_loss_weight",
        "backbone_name",
        "head_name",
        "head_width",
        "head_refine_channels",
        *GATE_DEFAULTS,
        "max_train_samples",
        "max_val_samples",
    )

    legacy_defaults = {
        "aux_loss_weight": 0.0,
        "early_stopping_patience": 0,
        "backbone_name": "demo",
        "head_name": "fpn",
        "head_width": 128,
        "head_refine_channels": 0,
        "max_train_samples": 0,
        "max_val_samples": 0,
    }

    if cfg.backbone_name == "seaformer":
        keys += ("seaformer_attention", "seaformer_depths", "seaformer_learnable_squeeze")

    for key in keys:
        previous_value = previous.get(
            key,
            legacy_defaults.get(key),
        )

        if previous_value != getattr(cfg, key):
            raise ValueError(
                f"Resume config {key} differs from checkpoint"
            )

    if (
        checkpoint.get("format_version") == 2
        and previous["data_root"] != cfg.data_root
    ):
        raise ValueError(
            "data_root cannot be changed during resume"
        )
