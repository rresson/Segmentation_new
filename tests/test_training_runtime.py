"""Cross-project regression checks. Run from the repository root with pytest."""
from pathlib import Path
import os
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SUITES = ("ADE20K", "cityscape")
PROJECTS = sorted(p.parent.parent for suite in SUITES
                  for p in (ROOT / suite).glob("*/segmentation/trainer.py"))


def test_matching_projects():
    ade, city = ({p.name for p in PROJECTS if p.parent.name == suite} for suite in SUITES)
    assert ade and ade == city
    assert all((p / "main.py").is_file() for p in PROJECTS)


@pytest.mark.parametrize("project", PROJECTS, ids=lambda path: str(path.relative_to(ROOT)))
def test_training_runtime(project, tmp_path):
    # Each project provides its own top-level 'segmentation' package.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(project), str(tmp_path)],
        cwd=project, check=True, timeout=180,
        env={**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3"},
    )


def check_checkpoint_defaults(root, cfg, model):
    """Old loader settings must not leak into new head or custom runs."""
    from dataclasses import asdict, replace
    from unittest.mock import patch

    import torch
    from segmentation import pipeline
    from segmentation.cli import main

    checkpoint = root / "old_model.pth"
    old = replace(cfg, batch_size=4, num_workers=0)
    torch.save({"model": model.state_dict(), "config": asdict(old)}, checkpoint)
    output_root = str(root / "runs")

    for choice, mode in [(2, "head"), (3, "custom")]:
        args = ["--choice", str(choice), "--checkpoint", str(checkpoint),
                "--output-root", output_root, "--data-root", str(root), "--device", "cpu",
                "--no-pretrained-stem"]
        if choice == 3:
            args += ["--trainable-prefixes", "decode_head"]

        # Exercise the real CLI, checkpoint validation, and stage configuration.
        with patch.object(pipeline, "run_experiment", return_value={"output_dir": str(root)}) as run, \
                patch.object(pipeline, "_record"):
            main(args)
            stage = run.call_args.args[0]
            assert (stage.mode, stage.resume, stage.batch_size, stage.num_workers) == (mode, "", 8, 2)

            main(args + ["--batch-size", "16", "--num-workers", "0"])
            stage = run.call_args.args[0]
            assert (stage.batch_size, stage.num_workers) == (16, 0)

            for workers, expected in [(None, 2), (0, 0)]:
                unset = replace(cfg, output_root=output_root, batch_size=None, num_workers=workers)
                pipeline.run_pipeline(unset, choice, checkpoint=str(checkpoint))
                stage = run.call_args.args[0]
                assert (stage.batch_size, stage.num_workers) == (8, expected)


def check_project(project, root):
    sys.path.insert(0, str(project))
    from segmentation import Config
    from segmentation.config import prepare_config
    from segmentation.dataset import build_loaders
    city = project.parent.name == "cityscape"
    if city:
        from segmentation.dataset import CityscapesDataset as Dataset
    else:
        from segmentation.dataset import ADE20KDataset as Dataset
    from segmentation.models import build_model
    from segmentation.metrics import SegmentationMetrics
    from segmentation.utils import seed_worker
    from profile_model import profile_training

    from PIL import Image
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "1"
    assert torch.get_num_threads() == 1
    rng = np.random.default_rng(42)
    for split, count in [("training", 17), ("validation", 2)]:
        if city:
            split = "train" if split == "training" else "val"
            images, masks = (root / k / split / "aachen" for k in ("leftImg8bit", "gtFine"))
        else:
            images, masks = (root / k / split for k in ("images", "annotations"))
        for folder in (images, masks):
            folder.mkdir(parents=True)
        for i in range(count):
            size = (48 + i, (96 if city else 50) + 2*i)
            image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
            if city:
                frame = f"aachen_000000_{i:06d}"
                suffix = "labelTrainIds" if i % 2 else "labelIds"
                mask = rng.integers(0, 19 if i % 2 else 34, size, dtype=np.uint8)
                mask[0, :3] = [0, 7, 255]
                Image.fromarray(image).save(images / f"{frame}_leftImg8bit.png")
                Image.fromarray(mask).save(masks / f"{frame}_gtFine_{suffix}.png")
            else:
                mask = rng.integers(0, 151, size, dtype=np.uint8)
                Image.fromarray(image).save(images / f"{i}.jpg")
                Image.fromarray(mask).save(masks / f"{i}.png")
    if city:
        defaults = Config()
        assert (defaults.num_classes, defaults.crop_size, defaults.val_short_side,
                defaults.val_max_side) == (19, 512, 512, 1024)
    cfg = prepare_config(Config(data_root=str(root / "gtFine" if city else root),
                                stem_pretrained=False, crop_size=48, val_short_side=48,
                                val_max_side=96 if city else 72))
    assert (cfg.batch_size, cfg.num_workers) == (8, 2)
    train, val = (Dataset(cfg, split) for split in ("training", "validation"))
    if city:
        assert val[0][1][0, :3].tolist() == [255, 0, 255]
        assert val[1][1][0, :3].tolist() == [0, 7, 255]
    device = torch.device("cpu")
    generator = torch.Generator().manual_seed(cfg.seed)
    loader, valid = build_loaders(train, val, cfg, device, generator)
    assert loader.persistent_workers and valid.persistent_workers
    assert loader.batch_size == 8 and valid.batch_size == 1
    assert loader.num_workers == valid.num_workers == 2
    before = generator.get_state()
    model = build_model(cfg)
    profile = profile_training(model, loader)
    assert list(profile["input_shape"]) == [8, 3, 48, 96 if city else 48]
    assert torch.equal(before, generator.get_state())
    assert loader._iterator is None  # Preview did not start the real workers.
    for epoch in (1, 2):
        generator.manual_seed(cfg.seed + epoch)
        batches = list(loader)
        if epoch == 1:
            iterator = loader._iterator
            first = batches[0][0]
        else:
            assert iterator is loader._iterator
            assert not torch.equal(first, batches[0][0])

    # Recreating workers for the next epoch was the old behavior. Preserve both
    # its shuffle order and its exact per-worker crops/flips on a resumed epoch.
    del iterator, loader
    reference = DataLoader(train, batch_size=8, num_workers=2, shuffle=True,
                           worker_init_fn=seed_worker,
                           generator=torch.Generator().manual_seed(cfg.seed + 2))
    for (x, y), (x_ref, y_ref) in zip(batches, reference, strict=True):
        assert torch.equal(x, x_ref) and torch.equal(y, y_ref)
    expected = [[48, 96], [49, 98]] if city else [[48, 50], [49, 52]]
    assert [list(y.shape[-2:]) for _, y in valid] == expected
    del valid

    check_checkpoint_defaults(root, cfg, model)
    cfg.batch_size, cfg.num_workers = 16, 0
    loader, valid = build_loaders(train, val, cfg, device, generator)
    assert not loader.persistent_workers and not valid.persistent_workers
    assert next(iter(loader))[0].shape[0] == 16

    metrics = SegmentationMetrics(3, 255, device)
    metrics.update(torch.tensor([[0, 0, 2, 1]]), torch.tensor([[0, 1, 255, 1]]))
    assert metrics.compute() == pytest.approx((0.5, 2 / 3))


if __name__ == "__main__":
    check_project(Path(sys.argv[1]), Path(sys.argv[2]))
