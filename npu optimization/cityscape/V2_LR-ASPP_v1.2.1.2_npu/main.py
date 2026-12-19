"""Cityscapes V2_LR-ASPP_v1.2.1.2 evaluation CLI. No training or package installation."""
import argparse
import os
from pathlib import Path

import config

os.environ.setdefault("OMP_NUM_THREADS", str(config.omp_num_threads))
os.environ.setdefault("MKL_NUM_THREADS", str(config.mkl_num_threads))

from v2_npu.evaluate import evaluate


def _path(value, base=None):
    text = str(value).strip().strip("\"'")
    if not text:
        raise ValueError("路径不能为空。")
    path = Path(text).expanduser()
    return (base / path if base is not None else path).resolve()


def _configured_path(value, default, prompt=None):
    if value is not None:
        return _path(value)
    if default:
        return _path(default, Path(config.__file__).resolve().parent)
    if prompt:
        return _path(input(prompt))
    raise ValueError("请在 config.py 或命令行中指定输出目录。")


def _settings(args):
    # Decide whether to prompt before filling in configured paths. Saving paths alone
    # must not silently change a menu-driven run into an unlabeled test export.
    split = args.split or config.split
    compare = config.compare if args.compare is None else args.compare
    if not split and args.checkpoint is None and args.data_root is None:
        print("1. val 验证（本地 mIoU）" + ("并对照原版 FP32" if compare is not False else ""))
        print("2. test 测试并导出官方提交文件")
        choice = input("请选择 [1/2，默认 2] ").strip() or "2"
        if choice not in ("1", "2"):
            raise ValueError("请选择 1 或 2。")
        split = "val" if choice == "1" else "test"
        if compare is None:
            compare = choice == "1"
    split = split or "test"
    if split not in ("val", "test"):
        raise ValueError("config.py 的 split 只允许空字符串、val 或 test。")
    if args.device not in ("auto", "cpu", "cuda"):
        raise ValueError("config.py 的 device 只允许 auto、cpu 或 cuda。")

    # A command-line deployment choice replaces the entire configured backend.
    if not (args.pytorch_only or args.export_onnx or args.hef is not None):
        args.export_onnx = config.export_onnx
        if config.hef:
            args.hef = _configured_path(None, config.hef)
    if args.export_onnx and args.hef is not None:
        raise ValueError("config.py 中 export_onnx=True 与 hef 路径不能同时使用。")
    if (compare is not None and not isinstance(compare, bool)) or not isinstance(args.export_onnx, bool):
        raise ValueError("compare 需为 True、False 或 None，export_onnx 需为 True 或 False。")

    checkpoint = _configured_path(args.checkpoint, config.checkpoint,
                                  "完整 Cityscapes V2_LR-ASPP_v1.2.1.2 checkpoint 路径 ")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"找不到模型 {checkpoint}")
    return dict(
        checkpoint=checkpoint,
        data_root=_configured_path(args.data_root, config.data_root, "Cityscapes 数据根目录或 gtFine 路径 "),
        output_root=_configured_path(args.output_root, config.output_root),
        split=split, device=args.device, compare=bool(compare),
        export_onnx=args.export_onnx, hef=args.hef,
        val_short_side=args.val_short_side, val_max_side=args.val_max_side,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cityscapes V2_LR-ASPP_v1.2.1.2 部署验证（仅推理，默认设置见 config.py）")
    parser.add_argument("--checkpoint", help="V2_LR-ASPP_v1.2.1.2 完整 19 类 .pth 文件")
    parser.add_argument("--data-root", help="包含 gtFine 和 leftImg8bit 的数据目录")
    parser.add_argument("--output-root", help="结果根目录，自动创建 split/runN")
    parser.add_argument("--split", choices=("val", "test"), help="val 可计算本地 mIoU，test 生成提交包")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=config.device,
                        help="PyTorch / 后处理设备，auto 优先使用 CUDA")
    parser.add_argument("--compare", action=argparse.BooleanOptionalAction,
                        help="开启或关闭与原版 FP32 的对照")
    parser.add_argument("--val-short-side", type=int, default=config.val_short_side, help="验证短边目标")
    parser.add_argument("--val-max-side", type=int, default=config.val_max_side, help="验证长边上限")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--export-onnx", action="store_true", help="同时导出并验证静态 ONNX")
    source.add_argument("--hef", type=Path, help="使用已编译 HEF 和 Hailo 硬件推理")
    source.add_argument("--pytorch-only", action="store_true", help="本次跳过配置中的 ONNX 导出或 HEF")
    args = parser.parse_args(argv)
    try:
        return evaluate(**_settings(args))
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
