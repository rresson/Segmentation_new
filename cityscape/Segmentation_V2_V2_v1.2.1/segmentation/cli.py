"""交互式训练与测试入口。--choice 4 或 --mode test 运行独立测试。"""
import argparse
import re
from dataclasses import replace

from . import Config, run_experiment


def add_decoder_arguments(parser):
    parser.add_argument("--projection-width", type=int, help="每路 Projection 输出通道，默认 64")
    parser.add_argument("--head-width", type=int, help="语义分支宽度，默认 200")
    parser.add_argument("--s4", dest="use_s4", action=argparse.BooleanOptionalAction, default=None,
                        help="开启或关闭 multilevel 头的 S4 细节分支，默认开启")


def add_config_arguments(parser, *, single_stage=True):
    """训练入口和 pipeline 共享数据、模型与优化配置参数。"""
    if single_stage:
        parser.add_argument("--mode", choices=("pretrain", "head", "custom", "test"))
    parser.add_argument("--trainable-prefixes", nargs="+", metavar="LAYER",
                        help="custom 训练范围，可指定多个模块或参数，例如 decode_head backbone.fusion3")
    parser.add_argument("--seed", type=int, help="基础随机种子，默认 42")
    parser.add_argument("--lr", "--learning-rate", dest="learning_rate", type=float,
                        help="当前阶段的初始学习率，默认 0.001")
    parser.add_argument("--min-lr", type=float, help="余弦衰减的最低学习率，默认 0.000001")
    parser.add_argument("--data-root", help="Cityscapes 根目录或其 gtFine 目录，默认在工程上一级")
    paths = ("output-root", "device")
    if single_stage:
        paths += ("output-dir", "run-name", "backbone-checkpoint", "model-checkpoint", "resume")
    for name in paths:
        parser.add_argument(f"--{name}")
    parser.add_argument("--batch-size", type=int, help="训练批大小，默认 8，显存充足时可尝试 16")
    parser.add_argument("--num-workers", type=int, help="每个数据加载器的工作进程数，默认 2，设为 0 关闭多进程")
    parser.add_argument("--crop-size", type=int, help="训练裁剪高度，宽度为其两倍，默认 512×1024")
    for name in ("epochs", "val-short-side",
                 "val-max-side", "max-train-samples", "max-val-samples"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--attention-type", choices=("original", "multiscale", "lepe"))
    parser.add_argument("--fusion-type", choices=("original", "enhanced"))
    add_decoder_arguments(parser)
    parser.add_argument("--segment-type", dest="head_name", choices=("original", "multilevel"))
    parser.add_argument("--aux", dest="use_aux", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--learnable-squeeze", dest="use_learnable_squeeze",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pretrained-stem", dest="stem_pretrained",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--aux-loss-weight", type=float)


def main(argv=None, *, pipeline_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser, single_stage=not pipeline_only)
    parser.add_argument("--choice", type=int, choices=(1, 2, 3, 4),
                        help="1/2/3 训练，4 独立测试，省略时显示交互菜单")
    parser.add_argument("--checkpoint", help="选项 2/3/4 的权重文件，测试使用 19 类完整 checkpoint")
    parser.add_argument("--pretrain-epochs", type=int)
    parser.add_argument("--head-epochs", type=int)
    parser.add_argument("--early-stopping-patience", type=int, metavar="N",
                        help="验证 mIoU 连续 N 轮未创新高时结束当前阶段；pipeline 默认 10，0 关闭")
    args = vars(parser.parse_args(argv))
    if args.get("mode") == "test":
        if args["choice"] is not None:
            parser.error("--mode test 与 --choice 4 任选其一。")
        args["mode"], args["choice"] = None, 4
    if args["trainable_prefixes"] is not None:
        args["trainable_prefixes"] = split_layer_names(" ".join(args["trainable_prefixes"]))
    pipeline_args = {key: args.pop(key) for key in
                     ("choice", "checkpoint", "pretrain_epochs", "head_epochs")}
    overrides = {key: value for key, value in args.items() if value is not None}
    if args.get("resume"):
        # 保留省略值，避免新实验的默认值覆盖旧断点设置。
        overrides.update(batch_size=args["batch_size"], num_workers=args["num_workers"])
    cfg = replace(Config(), **overrides)
    single_stage = not pipeline_only and (args.get("mode") is not None or bool(args.get("resume")))
    if single_stage:
        if any(value is not None for value in pipeline_args.values()):
            parser.error("--mode/--resume 不能与 --choice/--checkpoint/阶段轮数混用。")
        return run_experiment(cfg)
    for key in ("output_dir", "run_name", "backbone_checkpoint", "model_checkpoint"):
        if args.get(key) is not None:
            parser.error(f"--{key.replace('_', '-')} 用于单阶段训练，请同时指定 --mode；"
                         "pipeline 手动权重请用 --checkpoint。")
    return launch_pipeline(parser, cfg, **pipeline_args, layers_supplied=args["trainable_prefixes"] is not None,
                           explicit_options=overrides)


def split_layer_names(text):
    return tuple(part for part in re.split(r"[\s,，]+", text.strip()) if part)


def prompt_trainable_layers(names):
    from .freezing import validate_prefixes

    modules = sorted({".".join(name.split(".")[:2]) for name in names})
    print("可选整个 backbone、decode_head，或以下模块及其子层：")
    print("  " + "  ".join(modules))
    while True:
        try:
            answer = input("请输入训练层（多个用空格或逗号分隔，? 查看所有参数名）：").strip()
        except EOFError:
            raise SystemExit("未读取到训练层；非交互运行请指定 --trainable-prefixes。") from None
        if answer == "?":
            print("\n".join(names))
            continue
        try:
            return validate_prefixes(names, split_layer_names(answer))
        except ValueError as error:
            print(error)


def launch_pipeline(parser, cfg, *, choice, checkpoint, pretrain_epochs, head_epochs, layers_supplied=False,
                    explicit_options=None):
    from .pipeline import run_pipeline

    interactive = choice is None
    if interactive:
        print("1. 联合训练 backbone + head：pretrain → 冻结 backbone → 训练 head")
        print("2. 单独训练 head：手动选择 backbone，冻结 backbone")
        print("3. 自定义训练（custom）：加载已有模型，选择需要训练的层")
        print("4. 独立测试（test）：加载 19 类完整模型，导出预测，有完整标注时计算指标")
        while True:
            try:
                answer = input("请选择 [1/2/3/4]：").strip()
            except EOFError:
                parser.error("未读取到选项；命令行运行请指定 --choice 1/2/3/4。")
            if answer in ("1", "2", "3", "4"):
                choice = int(answer)
                break
            print("请输入 1、2、3 或 4。")

    if layers_supplied and choice != 3:
        parser.error("--trainable-prefixes 只适用于 pipeline 选项 3。")

    options = explicit_options or {}
    if choice == 4:
        supported = {"data_root", "output_root", "device", "num_workers", "val_short_side", "val_max_side"}
        invalid = sorted("--" + key.replace("_", "-") for key in options.keys() - supported)
        if invalid or pretrain_epochs is not None or head_epochs is not None:
            parser.error("测试从 checkpoint 恢复网络，无需训练或结构参数。" + " ".join(invalid))

    if choice in (2, 3, 4) and not checkpoint:
        if not interactive:
            parser.error("请手动指定 --checkpoint PATH。")
        try:
            checkpoint = input("请输入 checkpoint 文件路径：").strip().strip('"').strip("'")
        except EOFError:
            parser.error("未读取到 checkpoint 路径。")

    if choice == 4:
        return run_pipeline(cfg, 4, checkpoint=checkpoint or "",
                            test_resize=(options.get("val_short_side"), options.get("val_max_side")))

    # 保留直接传 --choice 3 的旧脚本所用的训练范围；交互菜单要求用户选择。
    layers = cfg.trainable_prefixes if layers_supplied else ("backbone",)
    if choice == 3 and interactive and not layers_supplied:
        layers = prompt_trainable_layers
    result = run_pipeline(cfg, choice, checkpoint=checkpoint or "", pretrain_epochs=pretrain_epochs,
                          head_epochs=head_epochs, layer_selection=layers)
    print(f"\n训练完成，实验目录：{result['run_dir']}", flush=True)
    for stage in ("pretrain", "head", "custom"):
        if stage in result:
            print(f"{stage}: {result[stage]['output_dir']}", flush=True)
    return result
