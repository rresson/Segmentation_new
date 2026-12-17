"""新训练器状态和上传网络 model_state_dict 的显式兼容适配。"""
from dataclasses import fields
from pathlib import Path
import torch
from .config import Config, network_kwargs
from .models.segmentor import BACKBONE_MODULES

ARCHITECTURE = "UploadedMobileV2SeaFormer_v1"
BACKBONE_OPTIONS = ("dim", "key_dim", "num_heads", "attn_ratio", "pos_shape",
                    "use_learnable_squeeze", "ffn_ratio", "expansion_ratio1",
                    "expansion_ratio2", "attention_type", "fusion_type")


def atomic_save(payload, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def export_backbone(model, cfg, path):
    atomic_save(dict(state_dict={k: v.detach().cpu() for k, v in model.backbone.state_dict().items()},
                     architecture=ARCHITECTURE, out_channels=model.backbone.out_channels,
                     network_config=network_kwargs(cfg), mean=cfg.mean, std=cfg.std), path)


def checkpoint_state(checkpoint):
    state = checkpoint
    for key in ("model_state_dict", "model", "state_dict"):
        if key in checkpoint:
            state = checkpoint[key]
            break
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Expected a nonempty state_dict or model/model_state_dict/state_dict container")
    return {k.removeprefix("module."): v for k, v in state.items()}


def adapt_full_state(state, use_aux):
    """原参数名 → 适配器参数名；张量不裁剪、不拼接，最终严格加载。"""
    converted = {}
    for name, value in state.items():
        first = name.split(".", 1)[0]
        if first in BACKBONE_MODULES:
            name = "backbone." + name
        elif first in ("segment_head", "auxiliary_head"):
            name = "decode_head." + name
        if not use_aux and name.startswith("decode_head.auxiliary_head."):
            continue  # 关闭辅助监督时，仅舍弃独立辅助头，主头及 backbone 严格加载。
        if name in converted:
            raise ValueError(f"Duplicate checkpoint key after prefix conversion: {name}")
        converted[name] = value
    return converted


def _lr_aspp_backbone(previous):
    """LR-ASPP 工程的 V2 编码器结构固定，注意力和 squeeze 配置单独保存。"""
    if (not previous.get("head_name", "").startswith("lr_aspp")
            or tuple(previous.get("seaformer_depths", ())) != (2, 2, 2)
            or "seaformer_attention" not in previous
            or "seaformer_learnable_squeeze" not in previous
            or "mean" not in previous or "std" not in previous):
        raise ValueError("Expected a complete LR-ASPP V2 SeaFormer backbone configuration")
    return dict(dim=64, key_dim=16, num_heads=4, attn_ratio=2, pos_shape=16,
                use_learnable_squeeze=previous["seaformer_learnable_squeeze"],
                ffn_ratio=2, expansion_ratio1=2, expansion_ratio2=2,
                attention_type=previous["seaformer_attention"], fusion_type="enhanced")


def validate_cityscapes_classes(checkpoint):
    """完整模型必须匹配 Cityscapes，选项 2 提取 backbone 时不检查原分类头。"""
    def check(classes, source):
        if classes != Config.num_classes:
            raise ValueError(
                f"Cityscapes 需要 {Config.num_classes} 类，checkpoint 的 {source} 为 {classes} 类。"
                "选项 3 和 --resume 不能跨类别加载完整模型。请用选项 2 迁移 backbone 并重新训练分割头。"
            )

    for key in ("config", "network_config", "model_config", None):
        metadata = checkpoint if key is None else checkpoint.get(key, {})
        for field in ("num_classes", "num_class"):
            if field in metadata:
                check(metadata[field], field)

    # 裸 state_dict 可能没有配置。检查各主分类器以及 PP-LiteSeg 和 V2 的顺序容器。
    state = next((checkpoint[key] for key in ("model_state_dict", "model", "state_dict")
                  if key in checkpoint), checkpoint)
    classifiers = (".classifier", ".low_classifier", ".high_classifier", ".detail_classifier",
                   ".classifier.1", ".auxiliary_head.head.4")
    for name, value in state.items():
        layer, _, param = name.rpartition(".")
        if (param in ("weight", "bias") and layer.endswith(classifiers)
                and isinstance(value, torch.Tensor) and value.ndim):
            check(value.shape[0], name)


def validate_metadata(checkpoint, cfg, full_model=False):
    if full_model:
        validate_cityscapes_classes(checkpoint)
    if "architecture" in checkpoint and checkpoint["architecture"] != ARCHITECTURE:
        raise ValueError("Checkpoint belongs to a different backbone architecture")
    if full_model and checkpoint.get("head_variant", cfg.head_variant) != cfg.head_variant:
        raise ValueError(f"Checkpoint head_variant differs from {cfg.head_variant}。"
                         "请使用选项 2 提取旧 backbone 并训练新分割头。")
    if "config" in checkpoint:
        previous = checkpoint["config"]
        if not full_model and previous.get("backbone_name") == "seaformer":
            network = _lr_aspp_backbone(previous)
        elif previous.get("backbone_name") == cfg.backbone_name:
            network = network_kwargs(Config(**previous))
        else:
            raise ValueError("Checkpoint backbone_name differs from uploaded MobileV2。"
                             "兼容的 V2 backbone 可通过选项 2 单独加载。")
        normalization = previous
    else:
        network = checkpoint.get("network_config", checkpoint.get("model_config", {})).copy()
        normalization = checkpoint
        if "model_config" in checkpoint:
            # 这些选项在上传 main_network 中有默认值。
            for key, value in dict(attention_type="original", fusion_type="original",
                                   segment_type="original", use_aux=True).items():
                network.setdefault(key, value)
        if "num_classes" in checkpoint:
            network["num_class"] = checkpoint["num_classes"]
    wanted = network_kwargs(cfg)
    options = BACKBONE_OPTIONS
    if full_model:
        options += ("segment_type", "hidden_channel", "num_class")
        if cfg.head_name == "multilevel":
            options += ("projection_width", "use_s4")
    for key in options:
        if key in network and network[key] != wanted[key]:
            hint = "。迁移旧分割头对应的 backbone 请使用选项 2。" if key not in BACKBONE_OPTIONS else ""
            raise ValueError(f"Checkpoint {key}={network[key]!r} differs from Config {wanted[key]!r}{hint}")
    for key in ("mean", "std"):
        if key in normalization and tuple(normalization[key]) != getattr(cfg, key):
            raise ValueError(f"Checkpoint {key} differs from input normalization")


def load_full_model(model, checkpoint, cfg):
    validate_metadata(checkpoint, cfg, full_model=True)
    state = adapt_full_state(checkpoint_state(checkpoint), cfg.use_aux)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(f"完整模型参数不匹配。若仅迁移 backbone，请使用选项 2。\n{error}") from error


def load_backbone(model, cfg):
    """保留 trainer.py 的函数接口；model_checkpoint 优先初始化完整模型。"""
    if cfg.model_checkpoint:
        checkpoint = torch.load(cfg.model_checkpoint, map_location="cpu", weights_only=True)
        load_full_model(model, checkpoint, cfg)
        print(f"Full model initialized: {cfg.model_checkpoint}", flush=True)
        return
    if not cfg.backbone_checkpoint:
        if not cfg.allow_random_backbone:
            raise ValueError("A trained backbone or full model checkpoint is required")
        print("New experiment: ImageNet stem; remaining modules random."
              if cfg.stem_pretrained else "New experiment: random initialization.", flush=True)
        return
    checkpoint = torch.load(cfg.backbone_checkpoint, map_location="cpu", weights_only=True)
    validate_metadata(checkpoint, cfg)
    state = checkpoint_state(checkpoint)
    if cfg.checkpoint_prefix:
        state = {k[len(cfg.checkpoint_prefix):]: v for k, v in state.items()
                 if k.startswith(cfg.checkpoint_prefix)}
    elif any(k.startswith("backbone.") for k in state):
        state = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
    else:
        # 独立 backbone 和原 main_network 使用相同的 stem/context/fusion 前缀。
        state = {k: v for k, v in state.items() if k.split(".", 1)[0] in BACKBONE_MODULES}
    model.backbone.load_state_dict(state, strict=True)
    print(f"Backbone initialized: {cfg.backbone_checkpoint}", flush=True)


def check_resume_config(checkpoint, cfg, trainable_names):
    validate_cityscapes_classes(checkpoint)
    required = {"model", "optimizer", "scheduler", "scaler", "epoch", "config",
                "trainable_names", "best_miou", "best_accuracy"}
    if checkpoint.get("config", {}).get("early_stopping_patience", 0):
        required.add("epochs_without_improvement")
    if not required.issubset(checkpoint):
        raise ValueError("resume requires this trainer's complete checkpoint; use model_checkpoint for uploaded weights")
    if checkpoint.get("head_variant") != cfg.head_variant:
        raise ValueError(f"--resume 需要 {cfg.head_variant} 的完整训练断点。"
                         "迁移旧 backbone 请使用选项 2。")
    if checkpoint["trainable_names"] != trainable_names:
        raise ValueError("Training parameter range changed; start a new experiment")
    # 初始化路径和输出位置不影响已恢复的权重；其余实验设置保持一致。
    initialization = {"output_root", "output_dir", "backbone_checkpoint", "model_checkpoint",
                      "checkpoint_prefix", "resume", "stem_pretrained", "allow_random_backbone",
                      "save_every", "device", "trainable_prefixes", "run_name"}
    # 旧版 V2 checkpoint 没有早停字段。
    previous = {"early_stopping_patience": 0, **checkpoint["config"]}
    for field in fields(Config):
        if field.name not in initialization and previous.get(field.name) != getattr(cfg, field.name):
            raise ValueError(f"Resume config {field.name} differs from checkpoint")
