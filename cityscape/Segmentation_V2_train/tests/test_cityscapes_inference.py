"""Run from this project. No network access or private Cityscapes data required."""
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
from PIL import Image
import pytest
import torch

from segmentation.cli import main
from segmentation.config import Config, prepare_config
from segmentation.dataset import CityscapesDataset
from segmentation.models import build_model
from segmentation.pipeline import run_pipeline


def frame(root, index, encoding=None, value=0):
    stem = f"berlin_000000_{index:06d}"
    images = root / "leftImg8bit/test/berlin"
    images.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (101, 49), color=(17, 44, 85)).save(images / f"{stem}_leftImg8bit.png")
    if encoding:
        masks = root / "gtFine/test/berlin"
        masks.mkdir(parents=True, exist_ok=True)
        raw = np.full((49, 101), value, dtype=np.uint8)
        raw[0] = 255
        Image.fromarray(raw).save(masks / f"{stem}_gtFine_{encoding}.png")


@pytest.fixture
def checkpoint(tmp_path):
    # The model will always choose trainId 0 (road), official labelId 7.
    cfg = prepare_config(Config(stem_pretrained=False, val_short_side=32, val_max_side=64,
                                max_val_samples=1, num_workers=0))
    model = build_model(cfg, initialize_stem=False)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    path = tmp_path / "run1/pretrain/best_miou.pth"
    path.parent.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "epoch": 8}, path)
    return path


def options(tmp_path):
    return ["--data-root", str(tmp_path / "gtFine"), "--device", "cpu",
            "--output-root", str(tmp_path / "runs"), "--num-workers", "0"]


def test_interactive_inference_without_train_or_val(tmp_path, checkpoint, monkeypatch):
    frame(tmp_path, 1, "labelIds", 7)
    frame(tmp_path, 2, "labelTrainIds", 1)
    original = checkpoint.read_bytes()
    answers = iter(["4", f'"{checkpoint}"'])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("segmentation.pipeline.run_experiment", lambda *a: pytest.fail("ran training"))
    result = main(options(tmp_path))
    assert result["choice"] == 4
    report = result["test"]
    assert report["status"] == "evaluated" and report["epoch"] == 8
    assert (report["val_short_side"], report["val_max_side"]) == (32, 64)
    assert report["num_images"] == report["labeled_images"] == 2
    assert report["valid_pixels"] == 2 * 48 * 101
    assert report["test_miou"] == 0.25 and report["test_accuracy"] == 0.5
    assert report["class_iou"]["road"] == 0.5
    assert report["class_iou"]["sidewalk"] == 0
    assert report["class_iou"]["sky"] is None
    out = Path(result["run_dir"])
    assert json.loads((out / "test_metrics.json").read_text()) == report
    assert checkpoint.read_bytes() == original and list(checkpoint.parent.iterdir()) == [checkpoint]
    assert not list((tmp_path / "runs").glob("run*"))
    assert not list(out.rglob("*.pth"))


def test_public_masks_missing_or_void_export_label_ids(tmp_path, checkpoint):
    # Unlabeled, ego vehicle and rectification border all map to ignore.
    for i in range(3):
        frame(tmp_path, i, "labelIds", i)
    frame(tmp_path, 3)
    args = options(tmp_path) + ["--checkpoint", str(checkpoint)]
    report = main(args + ["--choice", "4"], pipeline_only=True)["test"]
    assert report["missing_masks"] == 1 and report["void_only_masks"] == 3
    assert report["status"] == "predictions_only"
    assert report["test_miou"] is report["test_accuracy"] is None
    out = Path(report["output_dir"])
    with ZipFile(out / "submission.zip") as archive:
        assert len(archive.namelist()) == 4
        for i in range(4):
            name = f"berlin/berlin_000000_{i:06d}_pred.png"
            assert archive.read(name) == (out / "predictions" / name).read_bytes()
            with archive.open(name) as stream, Image.open(stream) as prediction:
                assert prediction.mode == "L" and prediction.size == (101, 49)
                assert np.all(np.asarray(prediction) == 7)
    # Partially labeled data cannot yield a score for the complete test split.
    frame(tmp_path, 4, "labelIds", 7)
    repeat = main(args + ["--mode", "test", "--val-short-side", "48", "--val-max-side", "96"])["test"]
    assert repeat["labeled_images"] == 1 and repeat["test_miou"] is None
    assert repeat["val_short_side"] == 48 and repeat["val_max_side"] == 96
    assert repeat["output_dir"] != str(out)
    assert len(list((out / "predictions").rglob("*.png"))) == 4


def test_invalid_inputs_do_not_start_a_run(tmp_path):
    cfg = Config(data_root=str(tmp_path), output_root=str(tmp_path / "runs"))
    path = tmp_path / "bad.pth"
    torch.save({"state_dict": {"x": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="完整模型"):
        run_pipeline(cfg, 4, checkpoint=str(path))
    torch.save({"config": {"num_classes": 150}}, path)
    with pytest.raises(ValueError, match="150"):
        run_pipeline(cfg, 4, checkpoint=str(path))
    with pytest.raises(FileNotFoundError, match="leftImg8bit"):
        CityscapesDataset(cfg, "test")
    for extra in ([], ["--checkpoint", str(path), "--epochs", "2"],
                  ["--checkpoint", str(path), "--trainable-prefixes", "backbone"]):
        with pytest.raises(SystemExit):
            main(options(tmp_path) + ["--choice", "4", *extra])
    assert not Path(cfg.output_root).exists()
