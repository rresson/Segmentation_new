"""Validate or export Cityscapes predictions without modifying the input checkpoint."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .checkpoint import load_checkpoint
from .cityscapes import LABEL_IDS, Metrics, frames, load_image, load_target
from .hailo import hailo_runner
from .model import resize


def _new_run(root: Path, split: str):
    folder = root / split
    folder.mkdir(exist_ok=True, parents=True)
    index = 1
    while True:
        path = folder / f"run{index}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def _prediction(scores, original_size):
    # Match LR-ASPP evaluation with one direct stride-4 to original-size interpolation.
    if not torch.isfinite(scores).all():
        raise FloatingPointError("模型输出含有 NaN 或 Inf，停止导出。")
    if tuple(scores.shape[-2:]) != original_size:
        scores = resize(scores, original_size)
    return scores.argmax(1)[0].to(dtype=torch.uint8, device="cpu").numpy()


def _save_prediction(folder, archive, source, pred):
    frame = source.name.removesuffix("_leftImg8bit.png")
    name = Path(source.parent.name) / f"{frame}_pred.png"
    path = folder / "predictions" / name
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(LABEL_IDS[pred]).save(path)
    if archive is not None:
        archive.write(path, name.as_posix())


@torch.inference_mode()
def _evaluate(pairs, cfg, size, device, run, on_chip, reference, folder, archive):
    metrics, baseline = Metrics(), Metrics()
    missing = void = differences = pixels = 0
    max_error = 0.0
    for i, (image, mask) in enumerate(pairs, 1):
        rgb, original_size = load_image(image, cfg)
        if tuple(rgb.shape[-2:]) != size:
            raise ValueError(f"{image} 缩放后为 {tuple(rgb.shape[-2:])}，部署图固定为 {size}。")
        target = load_target(mask, original_size)
        if target is None:
            missing += 1
        elif not np.any(target != 255):
            void += 1
            target = None

        # Only the stride-4 graph runs on the accelerator. The host keeps FP32 scores.
        x = rgb.to(device) if not on_chip or reference is not None else None
        low = run(rgb if on_chip else x)
        # LR-ASPP's native logits are stride 4. Resize directly to the original label grid.
        scores = low.to(device=device, dtype=torch.float32)
        pred = _prediction(scores, original_size)
        if target is not None:
            metrics.add(pred, target)
        if reference is not None:
            orig_scores = reference(x)
            orig = _prediction(orig_scores, original_size)
            max_error = max(max_error, (orig_scores - scores).abs().max().item())
            differences += int(np.count_nonzero(orig != pred))
            pixels += pred.size
            if target is not None:
                baseline.add(orig, target)
        _save_prediction(folder, archive, image, pred)
        if i % 50 == 0 or i == len(pairs):
            print(f"{i}/{len(pairs)}", flush=True)

    labeled = len(pairs) - missing - void
    complete = labeled == len(pairs)
    values = metrics.scores(complete)
    result = {
        "num_images": len(pairs), "labeled_images": labeled, "missing_masks": missing,
        "void_only_masks": void, "valid_pixels": int(metrics.matrix.sum()),
        "status": "evaluated" if complete else "predictions_only",
        **values,
    }
    if reference is not None:
        ref = baseline.scores(complete)
        result["comparison"] = {
            "reference_fp32": ref,
            "miou_delta_pp": 100 * (values["miou"] - ref["miou"]) if complete else None,
            "max_abs_error_at_stride4": max_error,
            "pixel_agreement_all_pixels": 1 - differences / pixels,
            "different_pixels": differences,
        }
    return result


@torch.no_grad()
def evaluate(*, checkpoint: Path, data_root: Path, output_root: Path, split="test",
             device="auto", compare=False, export_onnx=False, hef=None,
             val_short_side=None, val_max_side=None):
    if export_onnx and hef is not None:
        raise ValueError("请分别执行 ONNX 导出验证和 HEF 测试。")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA。请检查解释器、驱动和 CUDA 版 PyTorch。")
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model, cfg, epoch = load_checkpoint(checkpoint)
    # Both paths must see the same input, including when benchmarking another resolution.
    short = cfg.val_short_side if val_short_side is None else val_short_side
    maximum = cfg.val_max_side if val_max_side is None else val_max_side
    if type(short) is not int or type(maximum) is not int or not 32 <= short <= maximum:
        raise ValueError("验证尺寸需满足 32 <= val_short_side <= val_max_side，单位为整数像素。")
    cfg = replace(cfg, val_short_side=short, val_max_side=maximum)
    pairs = frames(data_root, split)
    sample, _ = load_image(pairs[0][0], cfg)
    size = tuple(sample.shape[-2:])
    on_chip = hef is not None
    folder = _new_run(output_root, split)
    report = {
        "model": "V2_LR-ASPP_v1.2.1.2", "graph_stride": 4,
        "split": split, "checkpoint": str(checkpoint.resolve()), "epoch": epoch,
        "data_root": str(data_root.resolve()), "output_root": str(output_root.resolve()),
        "backend": "hailort" if on_chip else "pytorch_fp32",
        "host_device": str(device), "input_hw": list(size), "num_classes": 19,
        "preprocess": {**asdict(cfg), "mean": list(cfg.mean), "std": list(cfg.std)},
        "prediction_encoding": "labelIds",
        "output_dir": str(folder.resolve()),
    }
    print(f"{split}={len(pairs)} | epoch={epoch} | backend={report['backend']} | "
          f"host={device} | input={size} | output={folder}", flush=True)

    if on_chip:
        report["hef"] = str(hef.resolve())
        reference = model.to(device) if compare else None
        runner = hailo_runner(hef, size)
    else:
        reference = deepcopy(model).to(device) if compare else None
        model.specialize(size)
        if export_onnx:
            from .export import export_checked
            report["onnx"] = export_checked(model, sample, folder / "v2_cityscapes.onnx")
            print("ONNX 首图验证通过", flush=True)
        runner = nullcontext(model.to(device))

    # An interrupted or failed run must never look like a complete test submission.
    tmp = folder / "submission.zip.tmp"
    with runner as run, (ZipFile(tmp, "x") if split == "test" else nullcontext()) as archive:
        result = _evaluate(pairs, cfg, size, device, run, on_chip, reference, folder, archive)
    if split == "test":
        tmp.rename(folder / "submission.zip")
    report.update(result)
    report[f"{split}_miou"] = report.pop("miou")
    report[f"{split}_accuracy"] = report.pop("accuracy")
    path = folder / f"{split}_metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")
    if report["status"] == "evaluated":
        print(f"{split} mIoU={result['miou']:.2%} | pixel accuracy={result['accuracy']:.2%}")
    else:
        print(f"有效标注 {result['labeled_images']}/{len(pairs)}，未计算整套指标。")
    if compare:
        comp = report["comparison"]
        print(f"与原版预测一致率 {comp['pixel_agreement_all_pixels']:.6%} | "
              f"分数最大绝对误差 {comp['max_abs_error_at_stride4']:.6g}")
        if comp["miou_delta_pp"] is not None:
            print(f"相对原版 mIoU {comp['miou_delta_pp']:+.4f} 个百分点")
    print(f"报告 {path}")
    if split == "test":
        print(f"官方评测提交文件 {folder / 'submission.zip'}")
    return report
