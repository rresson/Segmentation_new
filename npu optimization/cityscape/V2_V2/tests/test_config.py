"""Exercise the standalone launcher's settings without editing a user's config.py."""
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import main as cli


@pytest.fixture
def launch(tmp_path, monkeypatch):
    project = tmp_path / "V2 project"
    project.mkdir()
    (project / "weights.pth").touch()
    monkeypatch.chdir(tmp_path)
    # Simulate running in PyCharm with a working directory outside the project.
    settings = dict(__file__=str(project / "config.py"), checkpoint="weights.pth",
                    data_root="../dataset/gtFine", output_root="experiments", device="cpu",
                    split="val", compare=True, export_onnx=False, hef="",
                    val_short_side=256, val_max_side=512)
    for key, value in settings.items():
        monkeypatch.setattr(cli.config, key, value)
    monkeypatch.setattr(cli, "evaluate", lambda **kwargs: kwargs)
    return cli.main


def test_fixed_config_skips_all_prompts(launch, tmp_path):
    options = launch([])
    assert options["checkpoint"] == tmp_path / "V2 project/weights.pth"
    assert options["data_root"] == tmp_path / "dataset/gtFine"
    assert options["output_root"] == tmp_path / "V2 project/experiments"
    assert options["split"] == "val" and options["compare"]
    assert (options["val_short_side"], options["val_max_side"]) == (256, 512)


def test_flags_override_config_for_one_run(launch, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.config, "hef", "device.hef")
    (tmp_path / "other.pth").touch()
    options = launch(["--checkpoint", "other.pth", "--data-root", "data", "--output-root", "out",
                      "--split", "test", "--device", "auto", "--no-compare", "--export-onnx",
                      "--val-short-side", "32", "--val-max-side", "64"])
    assert options["checkpoint"] == tmp_path / "other.pth"
    assert options["data_root"] == tmp_path / "data"
    assert options["output_root"] == tmp_path / "out"
    assert options["split"] == "test" and not options["compare"] and options["device"] == "auto"
    assert options["export_onnx"] and options["hef"] is None
    assert (options["val_short_side"], options["val_max_side"]) == (32, 64)
    assert launch([])["hef"] == tmp_path / "V2 project/device.hef"


def test_configured_paths_keep_menu(launch, monkeypatch):
    monkeypatch.setattr(cli.config, "split", "")
    monkeypatch.setattr(cli.config, "compare", None)
    answers = iter(["1", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    val, test = launch([]), launch([])
    assert val["split"] == "val" and val["compare"]
    assert test["split"] == "test" and not test["compare"]


def test_backend_conflict_and_explicit_override(launch, monkeypatch, tmp_path):
    monkeypatch.setattr(cli.config, "export_onnx", True)
    monkeypatch.setattr(cli.config, "hef", "model.hef")
    with pytest.raises(SystemExit):
        launch([])
    options = launch(["--pytorch-only"])
    assert not options["export_onnx"] and options["hef"] is None
    options = launch(["--hef", "new.hef"])
    assert options["hef"].resolve() == tmp_path / "new.hef"
    assert not options["export_onnx"]
