from contextlib import nullcontext
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import MagicMock
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]


# The two deployment folders are standalone. Isolate their packages when
# running both suites in one process, including source paths with dots or hyphens.
def import_package(directory, alias):
    spec = importlib.util.spec_from_file_location(alias, directory / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)


PKG = "_npu_lr"
import_package(PROJECT / "v2_npu", PKG)
model_module = importlib.import_module(PKG + ".model")
V2, Position, resize = model_module.V2, model_module.Position, model_module.resize
load_checkpoint = importlib.import_module(PKG + ".checkpoint").load_checkpoint
load_image = importlib.import_module(PKG + ".cityscapes").load_image
evaluate = importlib.import_module(PKG + ".evaluate").evaluate
export_checked = importlib.import_module(PKG + ".export").export_checked

torch.set_num_threads(1)


def frame(root, split, index, value=None, encoding="labelIds"):
    name = f"berlin_000000_{index:06d}"
    folder = root / "leftImg8bit" / split / "berlin"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_leftImg8bit.png"
    Image.new("RGB", (128, 64), (54, 112, 84)).save(path)
    if value is not None:
        folder = root / "gtFine" / split / "berlin"
        folder.mkdir(parents=True, exist_ok=True)
        mask = np.full((64, 128), value, dtype=np.uint8)
        mask[0] = 255
        Image.fromarray(mask).save(folder / f"{name}_gtFine_{encoding}.png")
    return path


@pytest.fixture
def args(tmp_path):
    model = V2()
    for param in model.parameters():
        param.zero_()
    path = tmp_path / "best_miou.pth"
    torch.save({
        "model": model.state_dict(), "epoch": 5,
        "config": {"num_classes": 19, "max_val_samples": 1, "val_short_side": 32,
                   "val_max_side": 64, "mean": (0, 0, 0), "std": (1, 1, 1)},
    }, path)
    return dict(checkpoint=path, data_root=tmp_path / "gtFine", output_root=tmp_path / "runs",
                device="cpu", compare=True)


def test_full_val_and_original_checkpoint_untouched(tmp_path, args):
    original = args["checkpoint"].read_bytes()
    frame(tmp_path, "val", 1, 7)
    frame(tmp_path, "val", 2, 1, "labelTrainIds")
    report = evaluate(**args, split="val")
    assert report["input_hw"] == [32, 64] and report["epoch"] == 5
    assert report["num_images"] == report["labeled_images"] == 2
    assert report["valid_pixels"] == 2 * 63 * 128
    assert report["val_miou"] == 0.25 and report["val_accuracy"] == 0.5
    assert report["class_iou"]["road"] == 0.5 and report["class_iou"]["sky"] is None
    assert report["comparison"]["pixel_agreement_all_pixels"] == 1
    assert report["comparison"]["miou_delta_pp"] == 0
    dest = Path(report["output_dir"])
    assert json.loads((dest / "val_metrics.json").read_text(encoding="utf-8")) == report
    assert not (dest / "submission.zip").exists()
    assert original == args["checkpoint"].read_bytes()
    assert not list(args["output_root"].rglob("*.pth"))


def test_interactive_launcher_from_another_directory(tmp_path, args):
    frame(tmp_path, "val", 1, 7)
    target = tmp_path / "output with spaces"
    subprocess.run(
        [sys.executable, "-B", str(PROJECT / "main.py"), "--device", "cpu",
         "--output-root", str(target)], cwd=tmp_path, check=True, timeout=90,
        input=f'1\n"{args["checkpoint"]}"\n{tmp_path / "leftImg8bit"}\n', text=True,
    )
    report = json.loads((target / "val/run1/val_metrics.json").read_text(encoding="utf-8"))
    assert report["val_miou"] == 1.0 and report["comparison"]["miou_delta_pp"] == 0


def test_test_only_with_missing_void_and_partial_masks(tmp_path, args):
    for i in range(3):
        frame(tmp_path, "test", i, i)
    frame(tmp_path, "test", 3)
    report = evaluate(**args)
    assert report["status"] == "predictions_only"
    assert report["missing_masks"] == 1 and report["void_only_masks"] == 3
    assert report["test_miou"] is report["test_accuracy"] is report["class_iou"] is None
    assert report["comparison"]["miou_delta_pp"] is None
    out = Path(report["output_dir"])
    with ZipFile(out / "submission.zip") as archive:
        assert len(archive.namelist()) == 4
        with archive.open("berlin/berlin_000000_000002_pred.png") as f, Image.open(f) as image:
            assert image.size == (128, 64) and image.mode == "L"
            assert (np.asarray(image) == 7).all()
    frame(tmp_path, "test", 4, 7)
    repeat = evaluate(**args)
    assert repeat["output_dir"] != report["output_dir"]
    assert repeat["labeled_images"] == 1 and repeat["test_miou"] is None
    assert len(list(out.rglob("*.png"))) == 4


def test_labeled_test_and_wrong_splits(tmp_path, args):
    frame(tmp_path, "test", 1, 7)
    assert evaluate(**args)["test_miou"] == 1.0
    with pytest.raises(ValueError, match="val"):
        evaluate(**args, split="train")
    frame(tmp_path, "val", 1)
    with pytest.raises(FileNotFoundError, match="gtFine"):
        evaluate(**args, split="val")


def test_loader_rejects_wrong_models(tmp_path, args):
    path = args["checkpoint"]
    state = V2().state_dict()
    for payload in (
        {"model": state, "config": {"num_classes": 150}},
        {"model": state, "config": {"num_heads": 2}},
        {"model": state, "config": {"detail_source": "fusion3"}},
        {"model": state, "config": {"seaformer_depths": None}},
        {"model": V2().backbone.state_dict()},
        {"model": dict(state, unexpected=torch.tensor(0))},
    ):
        torch.save(payload, path)
        with pytest.raises(ValueError):
            load_checkpoint(path)
    torch.save({"model_state_dict": {"module." + k: v for k, v in state.items()}}, path)
    model, cfg, epoch = load_checkpoint(path)
    assert cfg.val_short_side == 512 and epoch is None
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    with pytest.raises(RuntimeError):
        model.train()
    with pytest.raises(ValueError, match="固定"):
        model.specialize((32, 64))(torch.rand(1, 3, 64, 128))


def test_hailo_buffer_contract_and_host_comparison(tmp_path, args, monkeypatch):
    """Check layout, shape guards and score handling, without pretending to test a chip."""
    image = frame(tmp_path, "val", 1, 7)
    hef = tmp_path / "example.hef"
    hef.touch()
    sdk = MagicMock()
    device = sdk.VDevice.return_value.__enter__.return_value
    model = device.create_infer_model.return_value
    model.inputs, model.outputs = [model.input()], [model.output()]
    model.input().shape = (32, 64, 3)
    model.output().shape = (8, 16, 19)
    configured = MagicMock()
    model.configure.return_value = nullcontext(configured)
    bindings = configured.create_bindings.return_value

    def run(batch, timeout):
        assert batch == [bindings] and timeout > 0
        rgb = bindings.input().set_buffer.call_args.args[0]
        assert rgb.shape == (32, 64, 3) and rgb.dtype == np.float32
        assert rgb.flags.c_contiguous
        np.testing.assert_allclose(rgb[0, 0], np.array([54, 112, 84]) / 255)
        scores = bindings.output().set_buffer.call_args.args[0]
        assert scores.shape == (8, 16, 19)
        scores.fill(0)
        scores[:, :, 1] = 2.0

    configured.run.side_effect = run
    monkeypatch.setitem(sys.modules, "hailo_platform", sdk)
    report = evaluate(**args, split="val", hef=hef)
    assert report["backend"] == "hailort" and report["val_miou"] == 0.0
    assert report["comparison"]["miou_delta_pp"] == -100
    assert report["comparison"]["max_abs_error_at_stride4"] == 2
    model.output().shape = (8, 16, 150)
    with pytest.raises(ValueError, match="HEF"):
        evaluate(**args, split="val", hef=hef)
    assert image.is_file()


@torch.no_grad()
def test_reference_from_original_cityscapes_project(tmp_path):
    # Only this regression test uses the training repo. All test inference is standalone.
    source_name = "Segmentation_V2_LR-ASPP_V1.2.1.2"
    paths = (p / "cityscape" / source_name / "segmentation" for p in PROJECT.parents)
    package = next((path for path in paths if path.is_dir()), None)
    if package is None:
        pytest.skip("Full training repository not present")
    pytest.importorskip("torchinfo")
    alias = PKG + "_original"
    import_package(package, alias)
    settings_module = importlib.import_module(alias + ".config")
    Config, prepare_config = settings_module.Config, settings_module.prepare_config
    CityscapesDataset = importlib.import_module(alias + ".dataset").CityscapesDataset
    build_model = importlib.import_module(alias + ".models").build_model

    torch.manual_seed(42)
    cfg = prepare_config(Config(data_root=str(tmp_path), stem_pretrained=False))
    source = build_model(cfg, initialize_stem=False).eval()
    # Exercise the attention and residual paths, which are zero-initialized at model creation.
    for m in source.modules():
        if isinstance(m, torch.nn.BatchNorm2d) and not m.weight.count_nonzero():
            m.weight.fill_(0.75)
        if isinstance(m, torch.nn.Conv2d) and not m.weight.count_nonzero():
            m.reset_parameters()
    path = tmp_path / "source.pth"
    torch.save({"model": source.state_dict(), "config": asdict(cfg), "epoch": 4}, path)
    model, settings, _ = load_checkpoint(path)
    assert sum(p.numel() for p in model.parameters()) == 980996
    assert set(source.state_dict()) == set(model.state_dict())
    image = frame(tmp_path, "val", 1, 7)
    x, _ = load_image(image, settings)
    original_input, _ = CityscapesDataset(cfg, "val")[0]
    torch.testing.assert_close(x[0], original_input, rtol=0, atol=0)
    for size in [(512, 1024), (33, 65)]:
        rgb = torch.randn(1, 3, *size)
        expected = source(rgb)
        opt, _, _ = load_checkpoint(path)
        torch.testing.assert_close(opt(rgb), expected, rtol=0, atol=0)
        opt.specialize(size)
        assert sum(isinstance(m, Position) and m.fixed is not None for m in opt.modules()) == 24
        low = opt(rgb)
        assert tuple(low.shape) == (1, 19, (size[0] + 3) // 4, (size[1] + 3) // 4)
        actual = low
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@torch.no_grad()
def test_static_onnx(tmp_path):
    for module in ("onnx", "onnxruntime", "onnxscript"):
        pytest.importorskip(module)
    x = torch.randn(1, 3, 64, 128)
    model = V2().specialize(x.shape[-2:])
    report = export_checked(model, x, tmp_path / "v2.onnx")
    assert report["output"] == [1, 19, 16, 32]
    assert report["operators"]["Resize"] == 5
    assert report["operators"]["Softmax"] == report["operators"]["MatMul"] == 24


@torch.no_grad()
def test_gate_preserves_original_window_and_nonconstant_grids():
    head = model_module.LRASPPHead()
    head.gate[0].weight.fill_(1 / 64)
    high = torch.zeros(1, 64, 32, 64)
    high[:, :, :, 49:] = 1
    head.optimized = True
    gate = head._channel_gate(high)
    assert gate.shape == (1, 168, 1, 1)
    assert (gate == 0.5).all()  # do not silently pool the rightmost 15 columns
    for h, w in [(16, 16), (32, 64), (64, 128)]:
        high = torch.randn(1, 64, h, w)
        head.optimized = False
        ref = head._channel_gate(high)
        head.optimized = True
        actual = head._channel_gate(high)
        torch.testing.assert_close(actual.expand_as(ref), ref, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_spatial_mask_uses_original_channels():
    head = model_module.LRASPPHead()
    s4 = torch.randn(1, 24, 17, 33)
    features = [torch.randn(1, 64, 9, 17) for _ in range(3)]
    expected = head(s4, *features)
    head.optimized = True
    actual = head(s4, *features)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_settings_launch_without_prompts(tmp_path, args):
    # Check actual config path handling when the console is outside this copy.
    folder = tmp_path / "standalone"
    folder.mkdir()
    shutil.copyfile(PROJECT / "main.py", folder / "main.py")
    shutil.copytree(PROJECT / "v2_npu", folder / "v2_npu")
    code = (PROJECT / "config.py").read_text(encoding="utf-8")
    (folder / "config.py").write_text(code + """
checkpoint = "../best_miou.pth"
data_root = "../gtFine"
output_root = "experiment"
device = "cpu"
split = "val"
compare = True
val_short_side = 64
val_max_side = 128
""", encoding="utf-8")
    frame(tmp_path, "val", 1, 7)
    subprocess.run([sys.executable, "-B", str(folder / "main.py"), "--no-compare"],
                   cwd=tmp_path, check=True, stdin=subprocess.DEVNULL, timeout=90)
    report = folder / "experiment/val/run1/val_metrics.json"
    values = json.loads(report.read_text(encoding="utf-8"))
    assert values["input_hw"] == [64, 128] and values["graph_stride"] == 4
    assert "comparison" not in values and values["val_miou"] == 1.0
