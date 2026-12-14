"""Cross-project regression checks. Run from the repository root with pytest."""
from pathlib import Path
import os
import subprocess
import sys

import pytest


PROJECTS = sorted(path.parent.parent for path in Path(__file__).resolve().parents[1].glob(
    "*/segmentation/trainer.py"
))


@pytest.mark.parametrize("project", PROJECTS, ids=lambda path: path.name)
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
    from segmentation.dataset import ADE20KDataset, build_loaders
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
        for parent in ("images", "annotations"):
            (root / parent / split).mkdir(parents=True)
        for i in range(count):
            size = (48 + i, 50 + 2*i)
            image = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
            mask = rng.integers(0, 151, size, dtype=np.uint8)
            Image.fromarray(image).save(root / "images" / split / f"{i}.jpg")
            Image.fromarray(mask).save(root / "annotations" / split / f"{i}.png")
    cfg = prepare_config(Config(data_root=str(root), stem_pretrained=False,
                                crop_size=48, val_short_side=48, val_max_side=72))
    assert (cfg.batch_size, cfg.num_workers) == (8, 2)
    train, val = (ADE20KDataset(cfg, split) for split in ("training", "validation"))
    device = torch.device("cpu")
    generator = torch.Generator().manual_seed(cfg.seed)
    loader, valid = build_loaders(train, val, cfg, device, generator)
    assert loader.persistent_workers and valid.persistent_workers
    assert loader.batch_size == 8 and valid.batch_size == 1
    assert loader.num_workers == valid.num_workers == 2
    before = generator.get_state()
    model = build_model(cfg)
    profile = profile_training(model, loader)
    assert list(profile["input_shape"]) == [8, 3, 48, 48]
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
    assert [list(y.shape[-2:]) for _, y in valid] == [[48, 50], [49, 52]]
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
