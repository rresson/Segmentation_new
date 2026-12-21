"""Synthetic coverage, including optional comparisons with the corresponding training package."""
from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Run independently or alongside all other similarly named deployment packages.
PKG = "_ade_wide_deployment"
spec = importlib.util.spec_from_file_location(PKG, ROOT / "v2_npu" / "__init__.py")
sys.modules[PKG] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules[PKG])
data = importlib.import_module(PKG + ".ade20k")
model_module = importlib.import_module(PKG + ".model")
checkpoints = importlib.import_module(PKG + ".checkpoint")
inference = importlib.import_module(PKG + ".evaluate")
frames, load_inputs, load_target = data.frames, data.load_inputs, data.load_target
V2, Position, resize = model_module.V2, model_module.Position, model_module.resize
Preprocess, load_checkpoint = checkpoints.Preprocess, checkpoints.load_checkpoint
_crop, _prediction, evaluate = inference._crop, inference._prediction, inference.evaluate
export_checked = importlib.import_module(PKG + ".export").export_checked

torch.set_num_threads(1)
MODEL_NAME = "V2_V2_v1.2.1"


def frame(root, name="a", hw=(43, 71), label=1, split="validation"):
    img = root / "images" / split / (name + ".jpg")
    img.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(379).integers(0, 256, (*hw, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img)
    if label is not None:
        mask = root / "annotations" / split / (name + ".png")
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full(hw, label, dtype=np.uint8)).save(mask)
    return img


def experiment(root):
    model = V2()
    for p in model.parameters():
        p.zero_()
    path = root / "best_miou.pth"
    torch.save({"model": model.state_dict(), "epoch": 7,
                "config": {"val_short_side": 32, "val_max_side": 64,
                           "num_classes": 150, "max_val_samples": 1}}, path)
    return dict(checkpoint=path, data_root=root, output_root=root / "runs",
                device="cpu", input_height=32, input_width=64)


def test_end_to_end_and_masks(tmp_path):
    args = experiment(tmp_path)
    binary = args["checkpoint"].read_bytes()
    frame(tmp_path, "a", (40, 80))
    frame(tmp_path, "b", (80, 40), 150)
    mask = tmp_path / "annotations/validation/b.png"
    indices = np.full((80, 40), 150, dtype=np.uint8)
    indices[:2] = 0
    indices[-2:] = 255
    Image.fromarray(indices).save(mask)
    report = evaluate(**args)
    assert report["model"] == MODEL_NAME and report["num_images"] == 2
    assert report["graph_stride"] == 4
    expected = 3200 / (3200 + 3040)
    assert report["val_miou"] == expected / 2 and report["val_accuracy"] == expected
    assert report["class_iou"]["150"] == 0 and report["class_iou"]["2"] is None
    comp = report["comparison"]
    assert comp["reference_fp32"]["miou"] == comp["native_fp32"]["miou"] == report["val_miou"]
    assert comp["different_pixels"] == comp["miou_delta_pp"] == comp["total_delta_pp"] == 0
    folder = tmp_path / "runs/val/run1"
    assert np.array_equal(np.array(Image.open(folder / "predictions/b.png")),
                          np.ones((80, 40), dtype=np.uint8))
    assert args["checkpoint"].read_bytes() == binary
    assert json.loads((folder / "val_metrics.json").read_text(encoding="utf-8")) == report
    limited = evaluate(**args, compare=False, max_samples=1)
    assert "comparison" not in limited and limited["num_images"] == 1
    assert Path(limited["output_dir"]).name == "run2"


def test_validation_errors_and_test_without_labels(tmp_path):
    args = experiment(tmp_path)
    frame(tmp_path, label=None)
    with pytest.raises(FileNotFoundError, match="validation"):
        evaluate(**args)
    frame(tmp_path, label=255)
    with pytest.raises(ValueError, match="有效"):
        evaluate(**args)
    frame(tmp_path, label=151)
    with pytest.raises(ValueError, match="150"):
        evaluate(**args)
    with pytest.raises(FileNotFoundError, match="val"):
        evaluate(**args, split="test")
    frame(tmp_path, label=None, split="testing")
    frame(tmp_path, "b", split="testing")
    report = evaluate(**args, split="test")
    assert report["status"] == "predictions_only" and report["test_miou"] is None
    assert report["comparison"]["miou_delta_pp"] is None
    assert report["missing_masks"] == 1 and report["comparison"]["pixel_agreement_all_pixels"] == 1
    assert len(list((Path(report["output_dir"]) / "predictions").glob("*.png"))) == 2
    with pytest.raises(ValueError):
        evaluate(**args, split="training")


def test_fixed_geometry_and_classwise_argmax(tmp_path):
    path = frame(tmp_path, hw=(151, 100))
    fixed, valid, native, hw = load_inputs(path, Preprocess(), (64, 96), True)
    assert hw == (151, 100) and valid == (64, 42)
    assert native.shape[-2:] == (387, 256)
    assert not fixed[..., 42:].count_nonzero()
    assert _crop(fixed, valid).shape[-2:] == valid
    assert frames(path.parent, "val", 0, 42) == frames(tmp_path, "val", 0, 42)
    assert frames(tmp_path / "annotations", "val", 0, 42)[1] == 1
    # Force multiple blocks, with a tied maximum on opposite sides of the split.
    logits = torch.zeros(1, 150, 4, 8)
    logits[:, (7, 149)] = 2
    assert np.all(_prediction(logits, (350, 340)) == 7)
    logits[:, 149] = 3
    assert np.all(_prediction(logits, (350, 340)) == 149)
    logits[:, 3] = torch.nan
    with pytest.raises(FloatingPointError):
        _prediction(logits, (10, 10))


def test_strict_state_and_mismatches(tmp_path):
    path = tmp_path / "a.pth"
    state = V2().state_dict()
    torch.save({"model_state_dict": {"module." + k: v for k, v in state.items()}}, path)
    model, config, _ = load_checkpoint(path)
    assert model.variant == MODEL_NAME and config.val_short_side == 256
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with pytest.raises(RuntimeError):
        model.train()
    key = "decode_head.segment_head.classifier.weight"
    for payload in [
        {**state, key: torch.zeros(19, 200, 1, 1)},
        {**state, key: torch.zeros(150, 128, 1, 1)},
        {"model": state, "config": {"num_classes": 19}},
        {"model": state, "config": {"num_heads": 3}},
        {"model": state, "head_variant": "V2_V2_v1.3.1"},
        {"model": model.backbone.state_dict()},
        {"model": dict(state, extra=torch.zeros(1))},
        {k: v for k, v in state.items() if "classifier" not in k},
    ]:
        torch.save(payload, path)
        with pytest.raises(ValueError):
            load_checkpoint(path)
    with pytest.raises(ValueError, match="固定"):
        model.specialize((32, 64))(torch.rand(1, 3, 64, 32))


def test_hailort_contract(tmp_path, monkeypatch):
    args = experiment(tmp_path)
    frame(tmp_path)
    path = tmp_path / "example.hef"
    path.touch()
    sdk = MagicMock()
    model = sdk.VDevice.return_value.__enter__.return_value.create_infer_model.return_value
    model.inputs, model.outputs = [model.input()], [model.output()]
    dims = (8, 16, 150)
    model.input().shape = (32, 64, 3)
    model.output().shape = dims
    configured = MagicMock()
    model.configure.return_value = nullcontext(configured)
    bindings = configured.create_bindings.return_value

    def run(batch, timeout):
        assert batch == [bindings] and timeout > 0
        x = bindings.input().set_buffer.call_args.args[0]
        assert x.shape == (32, 64, 3) and x.dtype == np.float32 and x.flags.c_contiguous
        out = bindings.output().set_buffer.call_args.args[0]
        assert out.shape == dims
        out.fill(0)
        out[..., 149] = 2.0

    configured.run.side_effect = run
    monkeypatch.setitem(sys.modules, "hailo_platform", sdk)
    result = evaluate(**args, hef=path)
    assert result["backend"] == "hailort" and result["val_miou"] == 0
    assert result["comparison"]["miou_delta_pp"] == -100
    assert result["comparison"]["preprocessing_delta_pp"] == 0
    assert result["comparison"]["total_delta_pp"] == -100
    assert np.all(np.array(Image.open(Path(result["output_dir"]) / "predictions/a.png")) == 150)
    model.output().shape = (*dims[:2], 19)
    with pytest.raises(ValueError, match="HEF"):
        evaluate(**args, hef=path)


def test_onnx(tmp_path):
    for module in ("onnx", "onnxruntime", "onnxscript"):
        pytest.importorskip(module)
    model = V2().specialize((64, 128))
    out = export_checked(model, torch.rand(1, 3, 64, 128), tmp_path / "test.onnx")
    assert out["output"] == [1, 150, 64 // model.stride, 128 // model.stride]
    assert out["output_name"] == f"scores_s{model.stride}"
    assert out["operators"]["MatMul"] == out["operators"]["Softmax"] == 24


@torch.no_grad()
def test_against_training_implementation(tmp_path):
    source, num_params = "Segmentation_V2_V2_v1.2.1", 983370
    directory = ROOT.parents[2] / "ADE20K" / source / "segmentation" if len(ROOT.parents) >= 3 else None
    if directory is None or not directory.is_dir():
        pytest.skip("Standalone download without source training project")
    pytest.importorskip("torchinfo")
    alias = PKG + "_source"
    spec = importlib.util.spec_from_file_location(alias, directory / "__init__.py")
    sys.modules[alias] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[alias])
    settings = importlib.import_module(alias + ".config")
    datasets = importlib.import_module(alias + ".dataset")
    engine = importlib.import_module(alias + ".engine")
    build = importlib.import_module(alias + ".models").build_model
    for i, hw in enumerate([(56, 32), (37, 57), (44, 44)]):
        frame(tmp_path, str(i), hw, i + 1)
    cfg = settings.prepare_config(settings.Config(
        data_root=str(tmp_path), stem_pretrained=False, device="cpu", max_val_samples=0,
        val_short_side=32, val_max_side=64, amp=False,
    ))
    torch.manual_seed(42)
    original = build(cfg, initialize_stem=False).eval()
    for layer in original.modules():
        if isinstance(layer, torch.nn.BatchNorm2d) and not layer.weight.count_nonzero():
            layer.weight.fill_(0.75)
        if isinstance(layer, torch.nn.Conv2d) and not layer.weight.count_nonzero():
            layer.reset_parameters()
    ckpt = tmp_path / "source.pth"
    payload = {"model": original.state_dict(), "epoch": 6, "config": asdict(cfg)}
    payload["head_variant"] = cfg.head_variant
    torch.save(payload, ckpt)
    ref, preprocess, _ = load_checkpoint(ckpt)
    assert ref.variant == MODEL_NAME and sum(p.numel() for p in ref.parameters()) == num_params
    dataset = datasets.ADE20KDataset(cfg, "validation")
    expected = engine.validate(original, torch.utils.data.DataLoader(dataset, batch_size=1),
                               cfg, torch.device("cpu"))
    report = evaluate(checkpoint=ckpt, data_root=tmp_path, output_root=tmp_path / "runs",
                      device="cpu", input_height=64, input_width=64)
    native = report["comparison"]["native_fp32"]
    assert (native["miou"], native["accuracy"]) == pytest.approx(expected, abs=1e-12)
    for i, (path, mask) in enumerate(frames(tmp_path, "val", 0, 42)[0]):
        rgb, target = dataset[i]
        _, _, native, hw = load_inputs(path, preprocess, (64, 64), True)
        torch.testing.assert_close(native[0], rgb, rtol=0, atol=0)
        np.testing.assert_array_equal(load_target(mask, hw), target.numpy())
    for hw in ((33, 65), (256, 256)):
        x = torch.randn(1, 3, *hw)
        truth = original(x)
        torch.testing.assert_close(ref(x), truth, rtol=0, atol=0)
        deployment = load_checkpoint(ckpt)[0].specialize(hw)
        assert sum(isinstance(m, Position) and m.fixed is not None for m in deployment.modules()) == 24
        low = deployment(x)
        torch.testing.assert_close(resize(low, hw), truth,
                                   rtol=1e-5, atol=1e-5)


def test_config_from_another_directory(tmp_path):
    experiment(tmp_path)
    frame(tmp_path)
    standalone = tmp_path / "standalone"
    shutil.copytree(ROOT / "v2_npu", standalone / "v2_npu")
    shutil.copyfile(ROOT / "main.py", standalone / "main.py")
    config = (ROOT / "config.py").read_text(encoding="utf-8")
    (standalone / "config.py").write_text(config + '''
checkpoint = "../best_miou.pth"
data_root = "../images/validation"
output_root = "result"
device = "cpu"
input_height = input_width = 64
''', encoding="utf-8")
    subprocess.run([sys.executable, str(standalone / "main.py")], cwd=tmp_path,
                   input="\n", text=True, check=True, timeout=90)
    report = json.loads((standalone / "result/val/run1/val_metrics.json").read_text(encoding="utf-8"))
    assert report["input_hw"] == [64, 64] and "comparison" in report
