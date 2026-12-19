"""Compare the ADE20K validation path, fixed-size reference and deployment backend."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .ade20k import Metrics, frames, load_inputs, load_target
from .checkpoint import load_checkpoint
from .hailo import hailo_runner
from .model import LR, NUM_CLASSES, resize


def _new_run(root, split):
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


def _prediction(scores, original_hw):
    """Interpolate FP32 logits before argmax. Limit peak RAM on large ADE images."""
    if not torch.isfinite(scores).all():
        raise FloatingPointError("模型分数含有 NaN 或 Inf。")
    h, w = original_hw
    # Bound the interpolated block to about 64 MiB. Keep the first class on ties.
    chunk = max(1, (16 * 1024 ** 2) // (h * w))
    best = pred = None
    for start in range(0, scores.shape[1], chunk):
        block = scores[:, start:start + chunk]
        if tuple(block.shape[-2:]) != original_hw:
            block = resize(block, original_hw)
        values, indices = block[0].max(0)
        if best is None:
            best, pred = values, indices
        else:
            take = values > best
            pred = torch.where(take, indices + start, pred)
            best = torch.maximum(best, values)
    return pred.to(device="cpu", dtype=torch.uint8).numpy()


def _crop(scores, valid, variant):
    # Both V2 heads emit input-sized reference scores. LR-ASPP stays at stride 4
    # until the direct resize to the annotation. Its stem rounds each axis up.
    h, w = valid
    if variant == LR:
        h, w = (h + 3) // 4, (w + 3) // 4
    return scores[:, :, :h, :w]


def _delta(new, old):
    return None if new["miou"] is None else 100 * (new["miou"] - old["miou"])


@torch.inference_mode()
def _evaluate(pairs, cfg, canvas, device, run, on_chip, reference, folder, variant, split):
    measured, fixed, native = Metrics(), Metrics(), Metrics()
    missing = void = differences = pixels = 0
    max_error = 0.0
    predictions = folder / "predictions"
    predictions.mkdir()
    for i, (image, mask) in enumerate(pairs, 1):
        rgb, valid, original_rgb, original_hw = load_inputs(image, cfg, canvas, reference is not None)
        target = load_target(mask, original_hw)
        if target is None:
            missing += 1
        elif not np.any(target != 255):
            void += 1

        x = rgb.to(device) if not on_chip or reference is not None else None
        low = run(rgb if on_chip else x).to(device=device, dtype=torch.float32)
        scores = low if variant == LR else resize(low, canvas)
        pred = _prediction(_crop(scores, valid, variant), original_hw)
        if target is not None:
            measured.add(pred, target)

        if reference is not None:
            ref = reference(x)
            ref_pred = _prediction(_crop(ref, valid, variant), original_hw)
            max_error = max(max_error, (ref - scores).abs().max().item())
            differences += int(np.count_nonzero(pred != ref_pred))
            pixels += pred.size
            if target is not None:
                fixed.add(ref_pred, target)
                native_pred = ref_pred if original_rgb is rgb else _prediction(
                    reference(original_rgb.to(device)), original_hw
                )
                native.add(native_pred, target)

        # Keep the source stem and the ADEChallengeData2016 1-based PNG encoding.
        Image.fromarray(pred + 1).save(predictions / (image.stem + ".png"))
        if i % 50 == 0 or i == len(pairs):
            print(f"{split} {i}/{len(pairs)}", flush=True)

    valid_pixels = int(measured.matrix.sum())
    if split == "val" and not valid_pixels:
        raise ValueError("验证集没有有效标注像素，无法计算 mIoU。")
    # As in the training validator, void pixels make no contribution. Public
    # or partial test annotations must never produce a misleading full score.
    complete = missing == 0 and valid_pixels > 0 and (split == "val" or void == 0)
    values = measured.scores(complete)
    result = {
        "num_images": len(pairs), "labeled_images": len(pairs) - missing - void,
        "missing_masks": missing, "void_only_masks": void, "valid_pixels": valid_pixels,
        "status": "evaluated" if complete else "predictions_only",
        f"{split}_miou": values["miou"], f"{split}_accuracy": values["accuracy"],
        "class_iou": values["class_iou"],
    }
    if reference is not None:
        a, b = native.scores(complete), fixed.scores(complete)
        result["comparison"] = {
            "native_fp32": a, "reference_fp32": b,
            "preprocessing_delta_pp": _delta(b, a),
            "miou_delta_pp": _delta(values, b),
            "total_delta_pp": _delta(values, a),
            "pixel_agreement_all_pixels": 1 - differences / pixels,
            "different_pixels": differences,
            "max_abs_error_at_stride4" if variant == LR else "max_abs_error_at_input_size": max_error,
        }
    return result


def _print_results(report, path):
    split = report["split"]
    comp = report.get("comparison")
    if report["status"] == "evaluated":
        if comp:
            print(f"原始输入 FP32 mIoU={comp['native_fp32']['miou']:.2%} | "
                  f"固定输入 FP32 mIoU={comp['reference_fp32']['miou']:.2%}")
        print(f"部署 {split} mIoU={report[split + '_miou']:.2%} | "
              f"pixel accuracy={report[split + '_accuracy']:.2%}")
        if comp:
            print(f"固定输入影响 {comp['preprocessing_delta_pp']:+.4f} 个百分点 | "
                  f"同输入部署影响 {comp['miou_delta_pp']:+.4f} 个百分点 | "
                  f"总变化 {comp['total_delta_pp']:+.4f} 个百分点")
    else:
        print("测试标注不完整，已导出预测，未计算整套指标。")
    if comp:
        print(f"同输入预测一致率 {comp['pixel_agreement_all_pixels']:.6%} | "
              f"不同像素 {comp['different_pixels']}")
    print(f"报告 {path}")


@torch.no_grad()
def evaluate(*, checkpoint: Path, data_root: Path, output_root: Path, split="val",
             device="auto", compare=True, input_height=256, input_width=256, max_samples=0,
             val_short_side=None, val_max_side=None, export_onnx=False, hef=None):
    if split == "validation":
        split = "val"
    if export_onnx and hef is not None:
        raise ValueError("请分别执行 ONNX 导出验证和 HEF 测试。")
    canvas = (input_height, input_width)
    if any(type(n) is not int or n < 32 for n in canvas):
        raise ValueError("部署输入高宽均需为至少 32 的整数。")
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError("max_samples 必须是非负整数，0 表示全部。")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA。请检查解释器、驱动和 CUDA 版 PyTorch。")
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model, cfg, epoch = load_checkpoint(checkpoint)
    cfg = replace(cfg,
                  val_short_side=cfg.val_short_side if val_short_side is None else val_short_side,
                  val_max_side=cfg.val_max_side if val_max_side is None else val_max_side)
    pairs, total = frames(data_root, split, max_samples, cfg.seed)
    on_chip = hef is not None
    folder = _new_run(output_root, split)
    report = {
        "model": model.variant, "graph_stride": model.stride, "split": split,
        "checkpoint": str(checkpoint.resolve()), "epoch": epoch,
        "data_root": str(data_root.resolve()), "output_root": str(output_root.resolve()),
        "backend": "hailort" if on_chip else "pytorch_fp32",
        "host_device": str(device), "input_hw": list(canvas), "num_classes": NUM_CLASSES,
        "available_images": total, "max_samples": max_samples,
        "preprocess": {**asdict(cfg), "mean": list(cfg.mean), "std": list(cfg.std),
                       "fixed_policy": "fit_then_pad_bottom_right_normalized_zero"},
        "prediction_encoding": "ADE20K 1..150", "output_dir": str(folder.resolve()),
    }
    print(f"{model.variant} | {split}={len(pairs)}/{total} | epoch={epoch} | "
          f"backend={report['backend']} | host={device} | input={canvas} | output={folder}", flush=True)
    if split == "val" and len(pairs) != 2000:
        print("本次验证图片数量与官方完整 validation 的 2000 张不同。")
    (folder / "images.txt").write_text("".join(p.name + "\n" for p, _ in pairs), encoding="utf-8")

    if on_chip:
        report["hef"] = str(hef.resolve())
        reference = model.to(device) if compare else None
        runner = hailo_runner(hef, canvas, model.stride)
    else:
        reference = deepcopy(model).to(device) if compare else None
        model.specialize(canvas)
        if export_onnx:
            from .export import export_checked
            sample = load_inputs(pairs[0][0], cfg, canvas, False)[0]
            report["onnx"] = export_checked(model, sample, folder / f"{model.variant}_ade20k.onnx")
            print("静态 ONNX 首图验证通过", flush=True)
        runner = nullcontext(model.to(device))

    with runner as run:
        report.update(_evaluate(pairs, cfg, canvas, device, run, on_chip,
                                reference, folder, model.variant, split))
    path = folder / f"{split}_metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")
    _print_results(report, path)
    return report
