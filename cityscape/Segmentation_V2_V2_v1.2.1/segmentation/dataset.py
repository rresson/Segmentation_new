"""Cityscapes 精细标注、同步几何增强和原图尺寸验证。"""

from __future__ import annotations

import random
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, get_worker_info
from .utils import cityscapes_root, seed_worker
from .config import Config, SINGLE_STAGE_DEFAULTS


# 官方 labelId 按 trainId 0..18 排列，其他 labelId 都是 void。
LABEL_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)
_LABEL_TO_TRAIN = np.full(256, 255, dtype=np.uint8)
_LABEL_TO_TRAIN[list(LABEL_IDS)] = np.arange(19, dtype=np.uint8)


def encode_mask(raw: np.ndarray, cfg: Config, *, train_ids: bool = False) -> np.ndarray:
    """按文件后缀确定编码。原始 7 是 road，预转换的 7 是 traffic sign。"""
    if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Cityscapes 需要单通道整型索引 PNG，不能使用彩色标注。")
    if train_ids:
        if not np.all(((raw >= 0) & (raw < cfg.num_classes)) | (raw == cfg.ignore_index)):
            raise ValueError("labelTrainIds 仅允许 0..18 或 255。")
        return raw.astype(np.int64)
    if not np.all(((raw >= -1) & (raw <= 33)) | (raw == 255)):
        raise ValueError("labelIds 仅允许 Cityscapes 原始类别 ID 或 255。")
    return _LABEL_TO_TRAIN[raw.astype(np.uint8)].astype(np.int64)


class EpochRandomSampler(RandomSampler):
    """每轮把增强种子与样本索引一起发送给常驻 worker。"""

    def __iter__(self):
        # 与每轮新建迭代器的 DataLoader 一样，先抽 worker 基础种子，再打乱。
        # 训练 loader 另用自己的 generator 启动进程，首轮和断点续训不会多抽一次。
        base_seed = int(torch.empty((), dtype=torch.int64).random_(generator=self.generator))
        for index in super().__iter__():
            yield index, base_seed


def build_loaders(train_set, val_set, cfg, device, train_generator):
    """保留原图验证和整轮打乱顺序，workers=0 时回退到单进程。"""
    persistent = cfg.num_workers > 0
    common = dict(num_workers=cfg.num_workers, persistent_workers=persistent,
                  pin_memory=device.type == "cuda")
    sampler = (EpochRandomSampler(train_set, generator=train_generator)
               if persistent else None)
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, sampler=sampler, shuffle=sampler is None,
        generator=torch.Generator().manual_seed(cfg.seed) if persistent else train_generator,
        worker_init_fn=seed_worker, **common,
    )
    # 验证标签保留原图尺寸，不同样本无法直接堆叠。
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        generator=torch.Generator().manual_seed(cfg.seed), **common,
    )
    return train_loader, val_loader


class CityscapesDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, cfg: Config, split: str) -> None:
        self.cfg = cfg
        self._worker_seed = None
        split = {"training": "train", "validation": "val"}.get(split, split)
        if split not in ("train", "val", "test"):
            raise ValueError(f"Cityscapes 仅支持 train、val、test，收到 {split!r}")
        self.split = split
        self.training = split == "train"
        root = cityscapes_root(cfg.data_root)
        image_dir = root / "leftImg8bit" / split
        mask_dir = root / "gtFine" / split
        self.images = sorted(image_dir.glob("*/*_leftImg8bit.png"))
        if not self.images:
            raise FileNotFoundError(
                f"未找到 {image_dir}/*/*_leftImg8bit.png。gtFine 仅含标注，需要同级 leftImg8bit。"
            )
        # test 总是读取整个 split，避免验证集的采样上限截断提交结果。
        limit = 0
        if split != "test":
            limit_name = "max_train_samples" if self.training else "max_val_samples"
            limit = getattr(cfg, limit_name)
            if limit is None:
                limit = SINGLE_STAGE_DEFAULTS[limit_name]
        if limit > 0 and len(self.images) > limit:
            rng = random.Random(cfg.seed + (0 if self.training else 10000))
            indices = sorted(rng.sample(range(len(self.images)), limit))
            self.images = [self.images[index] for index in indices]
        self.masks = []
        for image in self.images:
            city_dir = mask_dir / image.parent.name
            frame = image.name.removesuffix("_leftImg8bit.png")
            converted = city_dir / f"{frame}_gtFine_labelTrainIds.png"
            raw = city_dir / f"{frame}_gtFine_labelIds.png"
            if converted.is_file():
                self.masks.append(converted)
            elif raw.is_file():
                self.masks.append(raw)
            elif split == "test":
                self.masks.append(None)
            else:
                raise FileNotFoundError(f"{image} 缺少对应的 {raw} 或 {converted.name}")
        self.mean = torch.tensor(cfg.mean).view(3, 1, 1)
        self.std = torch.tensor(cfg.std).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int | tuple[int, int]) -> tuple[Tensor, Tensor]:
        if isinstance(index, tuple):
            index, base_seed = index
            worker = get_worker_info()
            # 单进程预览由 profile_training 保存和恢复主进程的 RNG。
            if worker is not None and self._worker_seed != base_seed:
                self._worker_seed = base_seed
                torch.random.default_generator.manual_seed(base_seed + worker.id)
                seed_worker(worker.id)
        cfg = self.cfg
        with Image.open(self.images[index]) as src:
            image = src.convert("RGB")
        mask_path = self.masks[index]
        if mask_path is not None:
            with Image.open(mask_path) as src:
                mask = src.copy()  # 保留索引值；不要 convert('RGB')。
            if image.size != mask.size:
                raise ValueError(f"图片和标注尺寸不一致：{self.images[index]}")
        width, height = image.size
        if self.training:
            # 图像和标签使用完全相同的缩放、裁剪与翻转参数。
            scale = (
                cfg.crop_size * random.uniform(*cfg.scale_range) / min(width, height)
            )
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = image.resize(size, Image.Resampling.BILINEAR)
            mask = mask.resize(size, Image.Resampling.NEAREST)
            crop_h, crop_w = cfg.crop_size, 2 * cfg.crop_size
            pad_w, pad_h = max(0, crop_w - size[0]), max(0, crop_h - size[1])
            image = ImageOps.expand(
                image,
                (0, 0, pad_w, pad_h),
                fill=tuple(round(255 * x) for x in cfg.mean),
            )
            mask = ImageOps.expand(mask, (0, 0, pad_w, pad_h), fill=cfg.ignore_index)
            left = random.randint(0, image.width - crop_w)
            top = random.randint(0, image.height - crop_h)
            box = (left, top, left + crop_w, top + crop_h)
            image, mask = image.crop(box), mask.crop(box)
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        else:
            # 验证和测试等比缩放输入图像，标签保留原始分辨率。
            scale = min(
                cfg.val_short_side / min(width, height),
                cfg.val_max_side / max(width, height),
            )
            image = image.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.Resampling.BILINEAR,
            )
        array = np.array(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        tensor = (tensor - self.mean) / self.std
        if mask_path is None:
            # 公开 test 可以只有 RGB。保留原图尺寸，全部忽略，绝不计入测试指标。
            label = torch.full((height, width), cfg.ignore_index, dtype=torch.long)
        else:
            train_ids = mask_path.name.endswith("_gtFine_labelTrainIds.png")
            label = torch.from_numpy(encode_mask(np.array(mask), cfg, train_ids=train_ids))
        return tensor, label
