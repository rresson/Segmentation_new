"""权重加载、独立 CNN 导出及断点续训兼容检查。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import Config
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


def validate_metadata(checkpoint, cfg, *, full_model=False):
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
        head = metadata.get("head_name")
        if head not in (None, "lr_aspp", "lr_aspp_v1_2_1", cfg.head_name) or "head_variant" in checkpoint:
            # The OS4 and bilateral releases record head_variant even when head_name is lr_aspp.
            raise ValueError(f"Unsupported full checkpoint head: {checkpoint.get('head_variant', head)}")
        if head is not None and metadata.get("head_refine_channels", 0) != cfg.head_refine_channels:
            raise ValueError("Full checkpoint head_refine_channels differs from current model")
        if head in ("lr_aspp_v1_2_1", cfg.head_name):
            for key in ("detail_source", "spatial_attention", "high_classifier_first"):
                if metadata.get(key) != getattr(cfg, key):
                    raise ValueError(f"Full checkpoint {key} differs from current model")
        if head == cfg.head_name and metadata.get("semantic_guidance") != cfg.semantic_guidance:
            raise ValueError("Full checkpoint semantic_guidance differs from current model")


def load_full_model(model, checkpoint, cfg):
    validate_metadata(checkpoint, cfg, full_model=True)
    state = checkpoint_state(checkpoint)
    head = checkpoint.get("config", checkpoint).get("head_name")
    high_bias = "decode_head.high_classifier.bias"
    low_bias = "decode_head.low_classifier.bias"
    gate_weight = "decode_head.spatial_attention.weight"
    guide_weight = "decode_head.semantic_guidance.weight"
    original = head == "lr_aspp" or (head is None and high_bias in state
                                      and gate_weight not in state and guide_weight not in state)
    previous = head == "lr_aspp_v1_2_1" or (head is None and high_bias not in state
                                           and guide_weight not in state)
    if original or previous:
        # Only known legacy additions are initialized; all existing tensors remain strict.
        target = model.decode_head.low_classifier
        required = [(low_bias, target.bias.shape),
                    ("decode_head.low_classifier.weight", target.weight.shape)]
        if original:
            required.append((high_bias, target.bias.shape))
        for key, shape in required:
            if key not in state or state[key].shape != shape:
                raise ValueError(f"Incompatible legacy LR-ASPP full checkpoint: {key}")
        if guide_weight in state or (original and gate_weight in state):
            raise ValueError("Unexpected attention in legacy LR-ASPP checkpoint")
        if previous:
            if high_bias in state:
                raise ValueError("Unexpected high classifier bias in V1.2.1 checkpoint")
            # V1.2.1 already merged both biases into low_bias. Preserve it exactly.
            state[high_bias] = torch.zeros_like(model.decode_head.high_classifier.bias)
        if original and cfg.spatial_attention:
            state[gate_weight] = torch.zeros_like(model.decode_head.spatial_attention.weight)
        if cfg.semantic_guidance:
            state[guide_weight] = torch.zeros_like(model.decode_head.semantic_guidance.weight)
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
    required = {"model", "config", "optimizer", "scheduler", "scaler", "epoch",
                "trainable_names", "best_miou", "best_accuracy"}
    if checkpoint.get("config", {}).get("early_stopping_patience", 0):
        required.add("epochs_without_improvement")
    if not required.issubset(checkpoint):
        raise ValueError("resume requires a complete training checkpoint")
    previous = checkpoint["config"]
    if previous.get("head_name") != cfg.head_name or "head_variant" in checkpoint:
        raise ValueError("从原版 LR-ASPP 微调请用 pipeline 选项 3 (--choice 3 --checkpoint PATH)。"
                         " --resume 需要 V1.2.1 guided 训练断点。")
    if checkpoint["trainable_names"] != trainable_names:
        raise ValueError(
            "The training parameter range changed. "
            "Please start a new experiment."
        )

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
        "backbone_name",
        "head_name",
        "head_width",
        "head_refine_channels",
        "detail_source",
        "spatial_attention",
        "high_classifier_first",
        "semantic_guidance",
        "aux_loss_weight",
        "max_train_samples",
        "max_val_samples",
    )

    legacy_defaults = {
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
