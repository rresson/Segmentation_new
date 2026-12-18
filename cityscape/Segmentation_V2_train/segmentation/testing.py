"""Independent Cityscapes test evaluation and official labelId prediction export."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .checkpoints import load_full_model, validate_cityscapes_classes
from .config import Config, prepare_config
from .dataset import CityscapesDataset, CLASS_NAMES, LABEL_IDS
from .engine import resize_logits
from .metrics import SegmentationMetrics
from .models import build_model
from .run_paths import _reserve_directory


def _load_model(request: Config, path: Path, resize):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("测试需要带 config 的完整模型 best_miou.pth 或 last.pth，不能只加载 backbone。")
    validate_cityscapes_classes(checkpoint)
    try:
        saved = Config(**checkpoint["config"])
    except TypeError as exc:
        raise ValueError("checkpoint 配置与当前工程不匹配，请选择同版本的完整模型。") from exc
    # 保留实际训练的结构、归一化和验证分辨率，禁用训练时的初始化来源。
    short, maximum = resize
    cfg = prepare_config(replace(
        saved, data_root=request.data_root, output_root=request.output_root,
        device=request.device, num_workers=request.num_workers, stem_pretrained=False,
        val_short_side=saved.val_short_side if short is None else short,
        val_max_side=saved.val_max_side if maximum is None else maximum,
        resume="", model_checkpoint="", backbone_checkpoint="", run_name="", output_dir="",
    ))
    model = build_model(cfg, initialize_stem=False)
    load_full_model(model, checkpoint, cfg)
    return model.eval(), cfg, checkpoint.get("epoch")


@torch.inference_mode()
def _predict(model, images, labels, cfg, device):
    images = images.to(device, non_blocking=device.type == "cuda")
    with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
        scores = model(images)
    # 与验证相同，先将 19 通道分数恢复到原图尺寸，再取 argmax。
    logits = resize_logits(scores.float(), labels, cfg.num_classes)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("测试输出含 NaN/Inf，已停止导出。")
    return logits.argmax(1).to(dtype=torch.uint8, device="cpu")


def _scores(metric, complete):
    if not complete:
        return {"test_miou": None, "test_accuracy": None, "class_iou": None}
    miou, accuracy = metric.compute()
    matrix = metric.matrix
    correct = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - correct
    per_class = {
        name: int(hit) / int(total) if total else None
        for name, hit, total in zip(CLASS_NAMES, correct, union)
    }
    return {"test_miou": miou, "test_accuracy": accuracy, "class_iou": per_class}


def run_test(config: Config, checkpoint: Path, *, resize=(None, None)) -> dict:
    """只读取 test。无公开真值时照常生成预测，绝不以 val 分数替代。"""
    model, cfg, epoch = _load_model(config, checkpoint, resize)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if cfg.device == "auto" else cfg.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("测试设备需为 cpu 或 cuda。")
    dataset = CityscapesDataset(cfg, "test")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda", prefetch_factor=1 if cfg.num_workers else None)
    model.to(device)
    output = _reserve_directory(Path(cfg.output_root) / "test")
    predictions = output / "predictions"
    predictions.mkdir()
    label_ids = np.asarray(LABEL_IDS, dtype=np.uint8)
    # PNG 导出需要 CPU 预测。直接与主机上的标签累计混淆矩阵，逐图不回传完整 logits。
    metric = SegmentationMetrics(cfg.num_classes, cfg.ignore_index, torch.device("cpu"))
    missing = void_only = 0
    print(f"test={len(dataset)} | device={device} | checkpoint={checkpoint} | output={output}", flush=True)

    # 仅在整套图片处理成功后发布 zip，避免把中断的结果当作完整提交。
    temporary = output / "submission.zip.tmp"
    archive = output / "submission.zip"
    with ZipFile(temporary, "x") as bundle:
        for i, (images, labels) in enumerate(loader):
            source = dataset.images[i]
            prediction = _predict(model, images, labels, cfg, device)
            if dataset.masks[i] is None:
                missing += 1
            elif not (labels != cfg.ignore_index).any():
                # 官方 test 标注通常只有 ego vehicle、边界等忽略区域。
                void_only += 1
            else:
                metric.update(prediction, labels)

            frame = source.name.removesuffix("_leftImg8bit.png")
            relative = Path(source.parent.name) / f"{frame}_pred.png"
            target = predictions / relative
            target.parent.mkdir(exist_ok=True)
            Image.fromarray(label_ids[prediction[0].numpy()]).save(target)
            bundle.write(target, relative.as_posix())
            if (i + 1) % 100 == 0 or i + 1 == len(dataset):
                print(f"test {i + 1}/{len(dataset)}", flush=True)
    temporary.replace(archive)

    labeled = len(dataset) - missing - void_only
    complete = labeled == len(dataset)
    report = {
        "split": "test", "checkpoint": str(checkpoint), "epoch": epoch,
        "num_images": len(dataset), "labeled_images": labeled,
        "missing_masks": missing, "void_only_masks": void_only,
        "valid_pixels": int(metric.matrix.sum()), "num_classes": cfg.num_classes,
        "val_short_side": cfg.val_short_side, "val_max_side": cfg.val_max_side,
        "prediction_encoding": "labelIds", "output_dir": str(output),
        "status": "evaluated" if complete else "predictions_only",
        **_scores(metric, complete),
    }
    (output / "test_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    if complete:
        print(f"test mIoU={report['test_miou']:.2%} | test accuracy={report['test_accuracy']:.2%}")
    else:
        print(f"有效标注 {labeled}/{len(dataset)}，缺失 {missing}，全忽略 {void_only}。"
              "未计算整套测试指标。官方公开 test 需要提交预测到 Cityscapes 评测服务器。")
    print(f"预测结果 {archive} | 测试报告 {output / 'test_metrics.json'}", flush=True)
    return report
