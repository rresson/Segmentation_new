"""单个 epoch 的训练与验证，保留上传脚本的损失和原图标签指标计算。"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import DataLoader
from .config import Config
from .freezing import set_training_mode
from .metrics import SegmentationMetrics


def resize_logits(logits: Tensor, labels: Tensor, num_classes: int) -> Tensor:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise ValueError(
            "分割头需输出 [B,C,H,W] logits；dict/tuple 输出请先在模型中适配。"
        )
    if logits.shape[1] != num_classes:
        raise ValueError("输出通道数必须等于类别数。")
    # 先插值 logits 再 argmax，而非插值离散类别。
    return functional.interpolate(
        logits, labels.shape[-2:], mode="bilinear", align_corners=False
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: Config,
    device: torch.device,
) -> float:
    set_training_mode(model, cfg.trainable_prefixes)
    loss_sum, pixel_count = 0.0, 0
    non_blocking = device.type == "cuda"
    for images, labels in loader:
        # DataLoader 的标签还在 CPU，先统计有效像素，避免为这个判断等待 GPU。
        count = int(torch.count_nonzero(labels != cfg.ignore_index))
        if count == 0:  # 全忽略裁剪不可计算 mean CE，否则会产生 NaN。
            continue
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, enabled=cfg.amp and device.type == "cuda"
        ):
            output = model(images)
            if cfg.use_aux:
                if not isinstance(output, tuple) or len(output) != 2:
                    raise ValueError("use_aux=True requires (main_logits, aux_logits)")
                main_logits, aux_logits = output
            else:
                main_logits, aux_logits = output, None
            logits = resize_logits(main_logits, labels, cfg.num_classes)
            loss = functional.cross_entropy(
                logits, labels, ignore_index=cfg.ignore_index
            )
            if aux_logits is not None:
                auxiliary = resize_logits(aux_logits, labels, cfg.num_classes)
                loss = loss + cfg.aux_loss_weight * functional.cross_entropy(
                    auxiliary, labels, ignore_index=cfg.ignore_index)
        # 更新前只取一次标量，同时用于非有限值保护和按有效像素加权的日志。
        loss_value = loss.detach().item()
        if not math.isfinite(loss_value):
            raise FloatingPointError("训练 loss 为 NaN/Inf，请检查输入或学习率。")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss_value * count
        pixel_count += count
    if pixel_count == 0:
        raise ValueError("本 epoch 无有效训练像素。")
    return loss_sum / pixel_count


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    cfg: Config,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    metric = SegmentationMetrics(cfg.num_classes, cfg.ignore_index, device)
    non_blocking = device.type == "cuda"
    all_finite = torch.ones((), dtype=torch.bool, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        with torch.autocast(
            device_type=device.type, enabled=cfg.amp and device.type == "cuda"
        ):
            output = model(images)
        # 验证标签保持原图尺寸；上采样 logits 到标签尺寸再计算指标。
        logits = resize_logits(output.float(), labels, cfg.num_classes)
        # 验证不更新权重，整个验证集结束后再读回检查结果。
        all_finite.logical_and_(torch.isfinite(logits).all())
        metric.update(logits.argmax(1), labels)
    if not all_finite:
        raise FloatingPointError("验证 logits 包含 NaN/Inf。")
    return metric.compute()
