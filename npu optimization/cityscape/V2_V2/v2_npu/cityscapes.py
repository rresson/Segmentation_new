"""Cityscapes evaluation only. Images are resized but masks keep their native resolution."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .checkpoint import Preprocess


LABEL_IDS = np.array([7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                      28, 31, 32, 33], dtype=np.uint8)
CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)
TO_TRAIN = np.full(256, 255, dtype=np.uint8)
TO_TRAIN[LABEL_IDS] = np.arange(19)


def frames(root: Path, split: str):
    if split not in ("test", "val"):
        raise ValueError("仅支持 test 或 val。")
    if root.name in ("gtFine", "leftImg8bit"):
        root = root.parent
    folder = root / "leftImg8bit" / split
    images = sorted(folder.glob("*/*_leftImg8bit.png"))
    if not images:
        raise FileNotFoundError(f"未找到 {folder}/*/*_leftImg8bit.png，请检查数据根目录。")
    pairs = []
    for image in images:
        masks = root / "gtFine" / split / image.parent.name
        frame = image.name.removesuffix("_leftImg8bit.png")
        mask = next((p for p in (masks / f"{frame}_gtFine_labelTrainIds.png",
                                 masks / f"{frame}_gtFine_labelIds.png") if p.is_file()), None)
        if mask is None and split == "val":
            raise FileNotFoundError(f"验证图片 {image} 缺少对应的 gtFine 标注。")
        pairs.append((image, mask))
    return pairs


def load_image(path: Path, cfg: Preprocess):
    with Image.open(path) as src:
        rgb = src.convert("RGB")
    width, height = rgb.size
    scale = min(cfg.val_short_side / min(width, height), cfg.val_max_side / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    rgb = rgb.resize(size, Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    mean = torch.tensor(cfg.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(cfg.std, dtype=torch.float32).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0), (height, width)


def load_target(path: Path | None, size):
    if path is None:
        return None
    with Image.open(path) as src:
        mask = np.array(src)
    if mask.shape != size or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"需要与原图等大的单通道索引标注 {path}")
    converted = path.name.endswith("_gtFine_labelTrainIds.png")
    low, high = (0, 18) if converted else (-1, 33)
    if not np.all(((low <= mask) & (mask <= high)) | (mask == 255)):
        raise ValueError(f"标注含不属于当前编码的类别 ID {path}")
    mask = mask.astype(np.uint8, copy=False)
    return mask if converted else TO_TRAIN[mask]


class Metrics:
    def __init__(self):
        self.matrix = np.zeros((19, 19), dtype=np.int64)

    def add(self, pred, target):
        valid = target != 255
        pairs = target[valid].astype(np.int32) * 19 + pred[valid]
        self.matrix += np.bincount(pairs, minlength=19 * 19).reshape(19, 19)

    def scores(self, complete):
        # Never present partial test labels or just void masks as a full-split score.
        if not complete or not self.matrix.sum():
            return {"miou": None, "accuracy": None, "class_iou": None}
        hit = self.matrix.diagonal()
        union = self.matrix.sum(0) + self.matrix.sum(1) - hit
        present = union > 0
        return {
            "miou": float(np.mean(hit[present] / union[present])),
            "accuracy": float(hit.sum() / self.matrix.sum()),
            "class_iou": {name: float(h / n) if n else None
                          for name, h, n in zip(CLASS_NAMES, hit, union)},
        }
