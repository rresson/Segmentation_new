"""ADE20K inference CLI. No training, network downloads or changes to the environment."""
import argparse
import os
from pathlib import Path

import config

os.environ.setdefault("OMP_NUM_THREADS", str(config.omp_num_threads))
os.environ.setdefault("MKL_NUM_THREADS", str(config.mkl_num_threads))

from v2_npu.evaluate import evaluate
from v2_npu.model import VARIANT


def _path(value, default, prompt=None):
    base = Path.cwd()
    if value is None:
        if default:
            base = Path(config.__file__).resolve().parent
            value = default
        elif prompt:
            value = input(prompt)
    text = str(value or "").strip().strip("\"'")
    if not text:
        raise ValueError("路径不能为空。")
    return (base / Path(text).expanduser()).resolve()


def _settings(args):
    split = args.split or config.split
    if not split and args.checkpoint is None and args.data_root is None:
        print(f"1. ADE20K {VARIANT} validation 验证（本地 mIoU）")
        print("2. 另备的 test 图片推理（无完整标注时只导出预测）")
        choice = input("请选择 [1/2，默认 1] ").strip() or "1"
        if choice not in ("1", "2"):
            raise ValueError("请选择 1 或 2。")
        split = "val" if choice == "1" else "test"
    split = split or "val"
    if split not in ("val", "validation", "test"):
        raise ValueError("config.py 中的 split 仅允许空字符串、val、validation 或 test。")
    if args.device not in ("auto", "cpu", "cuda"):
        raise ValueError("device 仅支持 auto、cpu 或 cuda。")
    compare = config.compare if args.compare is None else args.compare
    if compare is None:
        compare = split != "test"
    if not (args.pytorch_only or args.export_onnx or args.hef is not None):
        args.export_onnx = config.export_onnx
        if config.hef:
            args.hef = _path(None, config.hef)
    if not isinstance(compare, bool) or not isinstance(args.export_onnx, bool):
        raise ValueError("compare 和 export_onnx 请使用布尔值。")
    checkpoint = _path(args.checkpoint, config.checkpoint, f"完整 ADE20K {VARIANT} checkpoint 路径 ")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到权重 {checkpoint}")
    return dict(
        checkpoint=checkpoint,
        data_root=_path(args.data_root, config.data_root, "ADEChallengeData2016 根目录 "),
        output_root=_path(args.output_root, config.output_root),
        split=split, device=args.device, compare=compare, max_samples=args.max_samples,
        val_short_side=args.val_short_side, val_max_side=args.val_max_side,
        input_height=args.input_height, input_width=args.input_width,
        export_onnx=args.export_onnx, hef=args.hef,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"ADE20K {VARIANT} 部署验证（150 类，仅推理）")
    parser.add_argument("--checkpoint", help="完整 .pth 权重文件")
    parser.add_argument("--data-root", help="ADEChallengeData2016 根目录")
    parser.add_argument("--output-root", help="结果根目录")
    parser.add_argument("--split", choices=("val", "validation", "test"), help="默认使用 validation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=config.device)
    parser.add_argument("--compare", action=argparse.BooleanOptionalAction,
                        help="对比原始输入、固定输入和部署后端")
    parser.add_argument("--max-samples", type=int, default=config.max_samples, help="默认 0 表示不限")
    parser.add_argument("--input-height", type=int, default=config.input_height, help="部署输入高度")
    parser.add_argument("--input-width", type=int, default=config.input_width, help="部署输入宽度")
    parser.add_argument("--val-short-side", type=int, default=config.val_short_side, help="验证短边目标")
    parser.add_argument("--val-max-side", type=int, default=config.val_max_side, help="验证长边上限")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--export-onnx", action="store_true", help="同时导出静态 ONNX 并进行首图检查")
    source.add_argument("--hef", type=Path, help="已编译的 Hailo HEF 路径")
    source.add_argument("--pytorch-only", action="store_true", help="本次跳过配置中的 HEF 或 ONNX 导出")
    args = parser.parse_args(argv)
    try:
        return evaluate(**_settings(args))
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
