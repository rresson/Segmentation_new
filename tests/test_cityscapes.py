"""Check both Cityscapes encodings and the real folder layout without private data."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest


@pytest.fixture(scope="module")
def dataset():
    # The cross-project runtime suite also exercises every independent copy.
    project = Path(__file__).resolve().parents[1] / "cityscape" / "Segmentation_V2_train"
    sys.path.insert(0, str(project))
    try:
        from segmentation import dataset as module
        yield module
    finally:
        sys.path.pop(0)


def test_official_ids(dataset):
    cfg = dataset.Config()
    ids = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
    raw = np.array([list(range(34)) + [255, -1]], dtype=np.int16)
    expected = [ids.index(k) if k in ids else 255 for k in raw[0]]
    assert dataset.encode_mask(raw, cfg).tolist() == [expected]
    converted = np.array([list(range(19)) + [255]], dtype=np.uint8)
    assert np.array_equal(dataset.encode_mask(converted, cfg, train_ids=True), converted)
    for mask, converted in [(np.zeros((2, 2, 3), np.uint8), False),
                            (np.array([[1001]]), False), (np.array([[19]]), True)]:
        with pytest.raises(ValueError):
            dataset.encode_mask(mask, cfg, train_ids=converted)


def write_frame(root, split, name, raw=7):
    city = name.split("_")[0]
    images = root / "leftImg8bit" / split / city
    masks = root / "gtFine" / split / city
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (128, 64)).save(images / f"{name}_leftImg8bit.png")
    mask = masks / f"{name}_gtFine_labelIds.png"
    Image.new("L", (128, 64), raw).save(mask)
    return mask


def test_splits_cities_and_mask_priority(tmp_path, dataset):
    raw = write_frame(tmp_path, "val", "jena_000000_000001")
    write_frame(tmp_path, "val", "aachen_000000_000001", raw=33)
    write_frame(tmp_path, "train", "jena_000000_000001")
    converted = raw.with_name(raw.name.replace("labelIds", "labelTrainIds"))
    Image.new("L", (128, 64), 7).save(converted)
    write_frame(tmp_path, "test", "berlin_000000_000001", raw=26)
    write_frame(tmp_path, "test", "berlin_000000_000002", raw=0)
    for root in (tmp_path, tmp_path / "gtFine", tmp_path / "leftImg8bit"):
        cfg = dataset.Config(data_root=str(root), val_short_side=32, val_max_side=64)
        val = dataset.CityscapesDataset(cfg, "val")
        assert len(val) == 2
        assert [m.parent.name for m in val.masks] == ["aachen", "jena"]
        assert tuple(val[0][0].shape) == (3, 32, 64)
        assert tuple(val[0][1].shape) == (64, 128)
        assert [val[i][1].unique().item() for i in range(2)] == [18, 7]
        assert len(dataset.CityscapesDataset(cfg, "train")) == 1
        cfg.max_val_samples = 1
        test = dataset.CityscapesDataset(cfg, "test")
        assert not test.training and len(test) == 2
        assert [test[i][1].unique().item() for i in range(2)] == [13, 255]
        with pytest.raises(ValueError):
            dataset.CityscapesDataset(cfg, "unknown")


def test_no_background_shift_or_road_padding(tmp_path, dataset):
    raw = write_frame(tmp_path, "train", "bochum_000000_000001")
    raw.unlink()
    converted = raw.with_name(raw.name.replace("labelIds", "labelTrainIds"))
    Image.new("L", (128, 64), 0).save(converted)
    cfg = dataset.Config(data_root=str(tmp_path), crop_size=32, scale_range=(0.5, 0.5))
    image, label = dataset.CityscapesDataset(cfg, "train")[0]
    assert tuple(image.shape) == (3, 32, 64)
    assert int((label == 0).sum()) == 16 * 32
    assert int((label == 255).sum()) == 3 * 16 * 32


def test_no_silent_pairing_or_wrong_masks(tmp_path, dataset):
    cfg = dataset.Config(data_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="leftImg8bit"):
        dataset.CityscapesDataset(cfg, "val")
    mask = write_frame(tmp_path, "val", "jena_000000_000001")
    mask.rename(mask.with_name(mask.name.replace("labelIds", "instanceIds")))
    with pytest.raises(FileNotFoundError, match="jena_000000_000001_gtFine_labelIds"):
        dataset.CityscapesDataset(cfg, "val")
    Image.new("L", (64, 32)).save(mask)
    with pytest.raises(ValueError, match="尺寸不一致"):
        dataset.CityscapesDataset(cfg, "val")[0]
