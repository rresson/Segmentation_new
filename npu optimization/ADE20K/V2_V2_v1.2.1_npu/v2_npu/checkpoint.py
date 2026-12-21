"""Strict loading of a full ADE20K V2_V2_v1.2.1 checkpoint for inference."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from .model import NUM_CLASSES, VARIANT, V2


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
EXPECTED = dict(
    num_classes=NUM_CLASSES, num_class=NUM_CLASSES, ignore_index=255,
    attention_type="original", fusion_type="enhanced", dim=64, key_dim=16, num_heads=4,
    attn_ratio=2, pos_shape=16, use_learnable_squeeze=True, ffn_ratio=2,
    expansion_ratio1=2, expansion_ratio2=2,
    head_variant=VARIANT,
    backbone_name="uploaded_mobile_v2", head_name="multilevel", segment_type="multilevel",
    head_width=200, hidden_channel=200, projection_width=64, use_s4=True,
)


def _settings(payload):
    cfg = payload.get("config", {})
    for info in (payload, cfg, payload.get("network_config", {}), payload.get("model_config", {})):
        if not isinstance(info, dict):
            raise ValueError("checkpoint 元数据必须是字典。")
        for key, value in EXPECTED.items():
            if key in info and info[key] != value:
                raise ValueError(f"{VARIANT} 需要 {key}={value}，实际为 {info[key]}。")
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
    classifier = state.get("decode_head.segment_head.classifier.weight")
    if classifier is None or tuple(classifier.shape) != (NUM_CLASSES, 200, 1, 1):
        raise ValueError(f"需要 ADE20K {VARIANT} 完整 150 类权重。"
                         "请检查分割头版本和数据集，不能只加载 backbone。")
    return state


def load_checkpoint(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("请选择本项目保存的完整 checkpoint。")
    state = _state(payload)
    cfg = _settings(payload)
    model = V2()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"推理参数与 ADE20K {VARIANT} 不匹配。{exc}") from exc
    return model, cfg, payload.get("epoch")
