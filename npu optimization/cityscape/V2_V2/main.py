"""Cityscapes V2_V2 evaluation CLI. No training or package installation."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from v2_npu.evaluate import evaluate


def _path(value):
    value = value.strip().strip("\"'")
    if not value:
        raise ValueError("路径不能为空。")
    return Path(value).expanduser().resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cityscapes V2_V2 部署验证（仅推理）")
    parser.add_argument("--checkpoint", help="原版 V2_V2 完整 19 类 .pth 文件")
    parser.add_argument("--data-root", help="包含 gtFine 和 leftImg8bit 的数据目录")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parent / "runs" / "cityscape")
    parser.add_argument("--split", choices=("val", "test"), help="默认 test，val 可计算本地 mIoU")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="PyTorch / 后处理设备，auto 优先使用 CUDA")
    parser.add_argument("--compare", action="store_true", help="对照同一权重的原版 FP32 结果")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--export-onnx", action="store_true", help="同时导出并验证静态 ONNX")
    source.add_argument("--hef", type=Path, help="使用已编译 HEF 和 Hailo 硬件推理")
    args = parser.parse_args(argv)
    if args.split is None and not args.checkpoint and not args.data_root:
        print("1. val 验证并对照原版 FP32（本地 mIoU）")
        print("2. test 测试并导出官方提交文件")
        choice = input("请选择 [1/2，默认 2] ").strip() or "2"
        if choice not in ("1", "2"):
            parser.error("请选择 1 或 2。")
        args.split = "val" if choice == "1" else "test"
        args.compare = args.compare or choice == "1"
    args.split = args.split or "test"
    try:
        args.checkpoint = _path(args.checkpoint or input("完整 Cityscapes V2_V2 checkpoint 路径 "))
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"找不到模型 {args.checkpoint}")
        args.data_root = _path(args.data_root or input("Cityscapes 数据根目录或 gtFine 路径 "))
        return evaluate(**vars(args))
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
