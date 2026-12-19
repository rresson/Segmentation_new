"""Load the Cityscapes V2_V2_v1.2.1 inference state on CPU without training state or downloads."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from .model import V2


@dataclass(frozen=True)
class Preprocess:
    val_short_side: int = 512
    val_max_side: int = 1024
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    def __post_init__(self):
        if not 32 <= self.val_short_side <= self.val_max_side:
            raise ValueError("checkpoint 的验证分辨率无效。")
        if (len(self.mean) != 3 or len(self.std) != 3 or min(self.std) <= 0
                or not all(math.isfinite(x) for x in (*self.mean, *self.std))):
            raise ValueError("checkpoint 的 RGB 归一化配置无效。")


# A few settings, e.g. number of heads, can change the math without changing tensor shapes.
EXPECTED = {
    "num_classes": 19, "num_class": 19, "ignore_index": 255,
    "backbone_name": "uploaded_mobile_v2", "attention_type": "original",
    "fusion_type": "enhanced", "head_variant": "V2_V2_v1.2.1",
    "head_name": "multilevel", "head_width": 200,
    "projection_width": 64, "use_s4": True, "hidden_channel": 200, "dim": 64, "key_dim": 16, "num_heads": 4,
    "attn_ratio": 2, "pos_shape": 16, "use_learnable_squeeze": True,
    "ffn_ratio": 2, "expansion_ratio1": 2, "expansion_ratio2": 2,
}


def _settings(payload):
    cfg = payload.get("config", {})
    for info in (payload, cfg, payload.get("network_config", {}), payload.get("model_config", {})):
        if not isinstance(info, dict):
            raise ValueError("不支持的 checkpoint 元数据。")
        for key, expected in EXPECTED.items():
            if key in info and info[key] != expected:
                raise ValueError(f"需要 Cityscapes V2_V2_v1.2.1 的 {key}={expected}，实际为 {info[key]}。")
        if info.get("head_name", info.get("segment_type", "multilevel")) != "multilevel":
            raise ValueError("需要 V2_V2_v1.2.1 三路 multilevel 分割头。")
    return Preprocess(
        val_short_side=int(cfg.get("val_short_side", Preprocess.val_short_side)),
        val_max_side=int(cfg.get("val_max_side", Preprocess.val_max_side)),
        mean=tuple(cfg.get("mean", payload.get("mean", Preprocess.mean))),
        std=tuple(cfg.get("std", payload.get("std", Preprocess.std))),
    )


def _state(payload):
    weights = next((payload[k] for k in ("model", "model_state_dict", "state_dict")
                    if k in payload), payload)
    if not isinstance(weights, dict) or not weights:
        raise ValueError("需要完整 FP32 模型。")
    state = {}
    for name, value in weights.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("需要完整模型的 state_dict，不能只提供 backbone。")
        name = name.removeprefix("module.")
        root = name.partition(".")[0]
        if root in {"stem", "context1", "context2", "context3", "context_down1",
                    "context_down2", "fusion1", "fusion2", "fusion3"}:
            name = "backbone." + name
        elif root in {"segment_head", "auxiliary_head"}:
            name = "decode_head." + name
        if name.startswith("decode_head.auxiliary_head."):
            continue  # The original evaluation forward never calls the training-only head.
        if name in state:
            raise ValueError(f"checkpoint 参数重名 {name}")
        state[name] = value
    classifier = state.get("decode_head.segment_head.classifier.weight")
    if classifier is None or tuple(classifier.shape) != (19, 200, 1, 1):
        raise ValueError("需要 Cityscapes V2_V2_v1.2.1 完整 19 类模型，不能使用其他头或 backbone 权重。")
    return state


def load_checkpoint(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("请选择本项目保存的完整 checkpoint。")
    settings = _settings(payload)
    state = _state(payload)
    model = V2()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"权重与 Cityscapes V2_V2_v1.2.1 不匹配。{exc}") from exc
    return model, settings, payload.get("epoch")
