"""ADEChallengeData2016 input, original-size targets and dataset-wide IoU."""
from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .model import NUM_CLASSES


def frames(root: Path, split: str, limit: int, seed: int):
    if root.name in ("validation", "testing", "test") and root.parent.name in ("images", "annotations"):
        root = root.parent.parent
    elif root.name in ("images", "annotations"):
        root = root.parent
    if split == "val":
        subdir = "validation"
    elif split == "test":
        subdir = "testing" if (root / "images/testing").is_dir() else "test"
    else:
        raise ValueError("仅支持 val 或 test。")
    folder = root / "images" / subdir
    suffixes = {".jpg"} if split == "val" else {".jpg", ".jpeg", ".png"}
    images = sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in suffixes)
    if not images:
        hint = "公开 ADE20K 请选 1 或 --split val。" if split == "test" else ""
        raise FileNotFoundError(f"未找到 {folder} 下的图片。{hint}")
    total = len(images)
    if len({p.stem for p in images}) != total:
        raise ValueError("图片文件名去除扩展名后必须唯一。")
    if 0 < limit < total:
        # Identical subset selection to ADE20KDataset(validation).
        indices = sorted(random.Random(seed + 10000).sample(range(total), limit))
        images = [images[i] for i in indices]
    pairs = []
    for image in images:
        label = root / "annotations" / subdir / (image.stem + ".png")
        if not label.is_file():
            if split == "val":
                raise FileNotFoundError(f"缺失 validation 标注 {label}")
            label = None
        pairs.append((image, label))
    return pairs, total


def load_target(path: Path | None, size):
    if path is None:
        return None
    with Image.open(path) as mask:
        raw = np.array(mask)
    if raw.shape != size or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"需要与原图等大的单通道索引 PNG，收到 {path} {raw.shape}。")
    valid = (raw >= 1) & (raw <= NUM_CLASSES)
    if not np.all(valid | (raw == 0) | (raw == 255)):
        raise ValueError(f"{path} 应使用 ADE20K 类别 1..150，忽略值 0 或 255。")
    target = np.full(size, 255, dtype=np.uint8)
    target[valid] = raw[valid] - 1
    return target


def _tensor(image, hw, cfg):
    image = image.resize((hw[1], hw[0]), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).contiguous()
    mean = torch.tensor(cfg.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg.std, dtype=torch.float32).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def load_inputs(path: Path, cfg, canvas, compare):
    """Return fixed RGB, valid H×W, optional native validation RGB and original H×W."""
    with Image.open(path) as src:
        image = src.convert("RGB")
    w, h = image.size
    short_scale = min(cfg.val_short_side / min(w, h), cfg.val_max_side / max(w, h))
    native_hw = (max(1, round(h * short_scale)), max(1, round(w * short_scale)))
    # Resize once from the source. Only shrink further if the native input would overflow.
    scale = min(short_scale, canvas[0] / h, canvas[1] / w)
    valid = (max(1, round(h * scale)), max(1, round(w * scale)))
    content = _tensor(image, valid, cfg)
    native = None
    if compare:
        native = content if native_hw == valid else _tensor(image, native_hw, cfg)
    # Zero after normalization corresponds to mean RGB. Keep a stride-aligned origin.
    fixed = content
    if valid != canvas:
        fixed = F.pad(content, (0, canvas[1] - valid[1], 0, canvas[0] - valid[0]))
    return fixed, valid, native, (h, w)


class Metrics:
    def __init__(self):
        self.matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    def add(self, pred, target):
        valid = target != 255
        indices = target[valid].astype(np.int32) * NUM_CLASSES + pred[valid]
        counts = np.bincount(indices, minlength=NUM_CLASSES ** 2)
        self.matrix += counts.reshape(self.matrix.shape)

    def scores(self, complete):
        if not complete or not self.matrix.sum():
            return {"miou": None, "accuracy": None, "class_iou": None}
        hit = self.matrix.diagonal()
        union = self.matrix.sum(0) + self.matrix.sum(1) - hit
        present = union > 0
        return {
            "miou": float(np.mean(hit[present] / union[present])),
            "accuracy": float(hit.sum() / self.matrix.sum()),
            "class_iou": {str(i): float(a / b) if b else None
                          for i, (a, b) in enumerate(zip(hit, union), 1)},
        }
