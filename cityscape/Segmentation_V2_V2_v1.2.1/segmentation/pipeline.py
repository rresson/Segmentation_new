"""三种训练流程与独立的 Cityscapes 测试。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import torch

from .checkpoints import checkpoint_state, load_full_model, validate_cityscapes_classes, validate_metadata
from .config import Config, PIPELINE_DEFAULTS, prepare_config
from .models.segmentor import BACKBONE_MODULES
from .freezing import validate_prefixes
from .models import build_model
from .run_paths import _new_run
from .trainer import run_experiment
from .utils import resolve_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_run(checkpoint: Path, output_root: Path) -> Path:
    """只沿用当前输出根目录内的 run，外部权重在本项目按路径和文件指纹绑定。"""
    checkpoint = checkpoint.resolve()
    owner = checkpoint.parent.parent
    if owner.parent == output_root.resolve() and re.fullmatch(r"run[1-9][0-9]*", owner.name):
        return owner

    output_root.mkdir(parents=True, exist_ok=True)
    identity = {"checkpoint": str(checkpoint), "sha256": _sha256(checkpoint)}
    source_key = json.dumps(identity, sort_keys=True)
    # 跨进程保留外部权重的归属；事务避免同时启动时创建两个归属目录。
    with closing(sqlite3.connect(output_root / ".pipeline_sources.sqlite3", timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS sources (source TEXT PRIMARY KEY, run_name TEXT NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT run_name FROM sources WHERE source = ?", (source_key,)).fetchone()
        if row:
            owner = output_root / row[0]
            manifest = owner / "backbone_source.json"
            if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) == identity:
                return owner

        owner = _new_run(output_root)
        # 用户删除实验目录后，允许重新使用目录编号而不继承旧绑定。
        db.execute("DELETE FROM sources WHERE run_name = ? OR source = ?", (owner.name, source_key))
        (owner / "backbone_source.json").write_text(
            json.dumps(identity, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        db.execute("INSERT INTO sources VALUES (?, ?)", (source_key, owner.name))
    return owner


def _backbone_state(state):
    if any(name.startswith("backbone.") for name in state):
        return {name.removeprefix("backbone."): value for name, value in state.items()
                if name.startswith("backbone.")}
    return {name: value for name, value in state.items()
            if name.split(".", 1)[0] in BACKBONE_MODULES}


def _has_head(state) -> bool:
    return any(name.startswith(("decode_head.", "segment_head.")) for name in state)


def backbone_training_checkpoint(selected: Path, cfg: Config | None = None, *, preview=None) -> Path:
    """核对来源和配套权重，custom 分配实验编号前用预览模型严格检查完整参数。"""
    checkpoint = torch.load(selected, map_location="cpu", weights_only=True)
    state = checkpoint_state(checkpoint)
    if _has_head(state):
        if not _backbone_state(state):
            raise ValueError("所选 checkpoint 只有 head，需要同时包含 backbone 的完整模型。")
    else:
        paired_names = {"backbone_best_miou.pth": "best_miou.pth", "backbone_last.pth": "last.pth"}
        paired = selected.with_name(paired_names.get(selected.name, "best_miou.pth"))
        if selected.name not in paired_names or not paired.is_file():
            raise ValueError(
                "custom 需要含已有 head 和 backbone 的完整模型。请选择完整 best_miou.pth/last.pth，"
                "或保留 backbone_best_miou.pth/backbone_last.pth 同目录的配套完整 checkpoint。"
            )
        if cfg is not None:
            validate_metadata(checkpoint, cfg)
        checkpoint = torch.load(paired, map_location="cpu", weights_only=True)
        full = checkpoint_state(checkpoint)
        left, right = _backbone_state(state), _backbone_state(full)
        if not _has_head(full) or not left or left.keys() != right.keys() or any(
            not torch.equal(value, right[name]) for name, value in left.items()
        ):
            raise ValueError(f"所选 backbone 与配套完整 checkpoint 不匹配：{paired}")
        selected = paired

    if preview is not None:
        load_full_model(preview, checkpoint, cfg)
    elif cfg is not None:
        validate_metadata(checkpoint, cfg, full_model=True)
    else:
        validate_cityscapes_classes(checkpoint)
    return selected


def _record(report: dict, choice: int, selected: Path | None, loaded: Path | None) -> None:
    (Path(report["output_dir"]) / "pipeline.json").write_text(
        json.dumps({"choice": choice, "run_name": report["run_name"],
                    "head_variant": report["head_variant"],
                    "selected_checkpoint": str(selected) if selected else "",
                    "loaded_checkpoint": str(loaded) if loaded else "",
                    "epochs_completed": report["epochs_completed"],
                    "stopped_early": report["stopped_early"],
                    "output_dir": report["output_dir"]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_pipeline(config: Config, choice: int, *, checkpoint: str = "",
                 pretrain_epochs: int | None = None, head_epochs: int | None = None,
                 test_resize: tuple[int | None, int | None] = (None, None),
                 layer_selection: tuple[str, ...] | Callable[[list[str]], tuple[str, ...]] = ("backbone",)) -> dict:
    """1: pretrain→head；2: head-only；3: 选层微调；4: 仅测试。"""
    if choice not in (1, 2, 3, 4):
        raise ValueError("choice must be 1, 2, 3 or 4")
    if config.resume:
        raise ValueError("断点续训请单独使用 main.py --resume。")
    if any(value is not None and value < 1 for value in (pretrain_epochs, head_epochs)):
        raise ValueError("训练轮数必须大于 0")
    if choice == 1 and checkpoint:
        raise ValueError("选项 1 自动运行新的 pretrain；手动权重用于选项 2、3 或 4。")
    selected = resolve_path(checkpoint).resolve() if checkpoint else None
    if choice in (2, 3, 4) and (selected is None or not selected.is_file()):
        raise FileNotFoundError("请手动指定存在的 checkpoint 文件（--checkpoint）。")

    if choice == 4:
        from .testing import run_test

        if pretrain_epochs is not None or head_epochs is not None:
            raise ValueError("独立测试不接受训练轮数。")
        report = run_test(config, selected, resize=test_resize)
        return {"choice": 4, "run_dir": report["output_dir"], "test": report}

    # 路径、初始化和训练范围由所选流程确定；保留数据、网络和优化超参数。
    base = replace(config, output_dir="", run_name="", resume="",
                   backbone_checkpoint="", model_checkpoint="", checkpoint_prefix="")
    if choice in (2, 3):
        # 从权重开始新训练。脚本传入 None 时使用当前默认值，保留显式的 num_workers=0。
        if base.batch_size is None:
            base.batch_size = Config.batch_size
        if base.num_workers is None:
            base.num_workers = Config.num_workers
    base = prepare_config(base, training_defaults=PIPELINE_DEFAULTS)
    base.output_dir = ""  # 每个阶段仍由 run_paths 分配自己的目录。
    root = resolve_path(base.output_root).resolve()

    if choice == 1:
        pretrain = run_experiment(replace(
            base, mode="pretrain", epochs=pretrain_epochs or base.epochs,
        ))
        _record(pretrain, choice, None, None)
        owner = Path(pretrain["output_dir"]).parent
        source = Path(pretrain["output_dir"]) / "backbone_best_miou.pth"
        if not source.is_file():
            raise FileNotFoundError(f"pretrain 未生成最佳 backbone，head 阶段未启动：{source}")
        head = run_experiment(replace(
            base, mode="head", output_root=str(owner.parent), run_name=owner.name,
            backbone_checkpoint=str(source), epochs=head_epochs or base.epochs,
        ))
        _record(head, choice, source, source)
        return {"choice": choice, "run_dir": str(owner), "pretrain": pretrain, "head": head}

    weight_scope = "backbone 权重" if choice == 2 else "完整模型权重"
    print(
        f"Pipeline 选项 {choice} | 加载{weight_scope}，新建优化器和学习率计划 | "
        f"batch_size={base.batch_size} | num_workers={base.num_workers} | "
        f"persistent_workers={base.num_workers > 0} | lr={base.learning_rate:g}",
        flush=True,
    )
    if choice == 2:
        # 提前确认文件是可读的模型权重，避免给无效文件分配实验编号。
        checkpoint_data = torch.load(selected, map_location="cpu", weights_only=True)
        validate_metadata(checkpoint_data, base)
        if not _backbone_state(checkpoint_state(checkpoint_data)):
            raise ValueError("所选 checkpoint 不包含本网络的 backbone 权重。")
        del checkpoint_data
        owner = checkpoint_run(selected, root)
        head = run_experiment(replace(
            base, mode="head", output_root=str(owner.parent), run_name=owner.name,
            backbone_checkpoint=str(selected), epochs=head_epochs or base.epochs,
        ))
        _record(head, choice, selected, selected)
        return {"choice": choice, "run_dir": str(owner), "head": head}

    # 在分配 run 前核对当前 head/backbone 的真实参数名。预览不下载 ImageNet 权重。
    with torch.random.fork_rng(devices=[]):
        preview_cfg = prepare_config(replace(base, mode="custom"))
        preview = build_model(preview_cfg, initialize_stem=False)
        full_checkpoint = backbone_training_checkpoint(selected, preview_cfg, preview=preview)
        names = [name for name, _ in preview.named_parameters()]
        del preview
    requested = layer_selection(names) if callable(layer_selection) else layer_selection
    prefixes = validate_prefixes(names, requested)
    owner = _new_run(root)
    custom = run_experiment(replace(
        base, mode="custom", run_name=owner.name,
        model_checkpoint=str(full_checkpoint), trainable_prefixes=prefixes,
        allow_random_backbone=False,
    ))
    _record(custom, choice, selected, full_checkpoint)
    return {"choice": choice, "run_dir": str(owner), "custom": custom, "backbone": custom}  # 兼容旧调用方
