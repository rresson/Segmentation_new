"""Detect the inference graph from a complete ADE20K checkpoint, then load strictly."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from .model import BASE, WIDE, LR, NUM_CLASSES, V2


@dataclass(frozen=True)
class Preprocess:
    val_short_side: int = 256
    val_max_side: int = 512
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    seed: int = 42

    def __post_init__(self):
        if (type(self.val_short_side) is not int or type(self.val_max_side) is not int
                or not 32 <= self.val_short_side <= self.val_max_side):
            raise ValueError("验证尺寸应满足 32 <= val_short_side <= val_max_side。")
        if (len(self.mean) != 3 or len(self.std) != 3 or min(self.std) <= 0
                or not all(math.isfinite(x) for x in (*self.mean, *self.std))):
            raise ValueError("checkpoint 的 RGB 归一化配置无效。")


# A different head count or attention mode can change inference with identical tensor shapes.
COMMON = dict(
    num_classes=NUM_CLASSES, num_class=NUM_CLASSES, ignore_index=255,
    attention_type="original", fusion_type="enhanced", dim=64, key_dim=16, num_heads=4,
    attn_ratio=2, pos_shape=16, use_learnable_squeeze=True, ffn_ratio=2,
    expansion_ratio1=2, expansion_ratio2=2,
)
THREE_TAP = dict(backbone_name="uploaded_mobile_v2", head_name="multilevel",
                 segment_type="multilevel")
SETTINGS = {
    BASE: dict(**THREE_TAP, head_width=128, hidden_channel=128, projection_width=32, use_s4=False),
    WIDE: dict(**THREE_TAP, head_width=200, hidden_channel=200, projection_width=64, use_s4=True),
    LR: dict(backbone_name="seaformer", head_name="lr_aspp_s4_f1_f2", head_width=168,
             head_refine_channels=552, detail_source="fusion1", spatial_attention=True,
             high_classifier_first=True, semantic_guidance=True, seaformer_attention="original",
             seaformer_learnable_squeeze=True),
}


def _settings(payload, variant):
    cfg = payload.get("config", {})
    expected = {**COMMON, **SETTINGS[variant], "head_variant": variant}
    for info in (payload, cfg, payload.get("network_config", {}), payload.get("model_config", {})):
        if not isinstance(info, dict):
            raise ValueError("checkpoint 元数据必须是字典。")
        for key, value in expected.items():
            if key in info and info[key] != value:
                raise ValueError(f"{variant} 需要 {key}={value}，实际为 {info[key]}。")
        if info.get("seaformer_depths", (2, 2, 2)) not in ((2, 2, 2), [2, 2, 2]):
            raise ValueError("仅支持 SeaFormer 深度 (2, 2, 2)。")
    return Preprocess(
        val_short_side=cfg.get("val_short_side", Preprocess.val_short_side),
        val_max_side=cfg.get("val_max_side", Preprocess.val_max_side),
        mean=tuple(cfg.get("mean", payload.get("mean", Preprocess.mean))),
        std=tuple(cfg.get("std", payload.get("std", Preprocess.std))),
        seed=int(cfg.get("seed", Preprocess.seed)),
    )


def _state(payload):
    weights = next((payload[k] for k in ("model", "model_state_dict", "state_dict")
                    if k in payload), payload)
    if not isinstance(weights, dict) or not weights:
        raise ValueError("请提供包含 backbone 和分割头的完整模型。")
    state = {}
    for name, value in weights.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("需要完整模型的 state_dict。")
        name = name.removeprefix("module.")
        root = name.partition(".")[0]
        if root in {"stem", "context1", "context2", "context3", "context_down1",
                    "context_down2", "fusion1", "fusion2", "fusion3"}:
            name = "backbone." + name
        elif root in {"segment_head", "auxiliary_head"}:
            name = "decode_head." + name
        if name.startswith("decode_head.auxiliary_head."):
            continue  # Only used by the training loss.
        if name in state:
            raise ValueError(f"checkpoint 参数重名 {name}")
        state[name] = value
    return state


def _identify(state):
    keys = {
        ("decode_head.segment_head.classifier.weight", 128): BASE,
        ("decode_head.segment_head.classifier.weight", 200): WIDE,
        ("decode_head.low_classifier.weight", 24): LR,
    }
    for (key, channels), variant in keys.items():
        if key in state and tuple(state[key].shape) == (NUM_CLASSES, channels, 1, 1):
            return variant
    raise ValueError("请提供 ADE20K 完整 150 类 checkpoint，支持 V2_V2、V2_V2_v1.2.1、"
                     "V2_LR-ASPP_v1.2.1.2。仅 backbone 和 Cityscapes 权重无法使用。")


def load_checkpoint(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("请选择本项目保存的完整 checkpoint。")
    state = _state(payload)
    variant = _identify(state)
    cfg = _settings(payload, variant)
    model = V2(variant)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"推理参数与 ADE20K {variant} 不匹配。{exc}") from exc
    return model, cfg, payload.get("epoch")
