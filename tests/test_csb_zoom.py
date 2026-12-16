from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.train_augmentation import (
    YoloBox,
    csb_zoom_crops,
    csb_zoom_priority,
    effective_number_weights,
)
from src.evaluation.fair_benchmark import prepare_train_augmentation_dataset


def test_effective_number_gives_rare_class_more_weight() -> None:
    weights = effective_number_weights(Counter({0: 1000, 1: 10}), beta=0.999)
    assert weights[1] > weights[0]
    assert abs(sum(weights.values()) / 2 - 1.0) < 1e-12


def test_priority_increases_for_small_and_rare_objects() -> None:
    counts = Counter({0: 1000, 1: 10})
    common_large = YoloBox(0, 0.5, 0.5, 0.2, 0.2)
    common_small = YoloBox(0, 0.5, 0.5, 0.02, 0.02)
    rare_small = YoloBox(1, 0.5, 0.5, 0.02, 0.02)
    large_score = csb_zoom_priority(common_large, counts)[0]
    small_score = csb_zoom_priority(common_small, counts)[0]
    rare_score = csb_zoom_priority(rare_small, counts)[0]
    assert small_score > large_score
    assert rare_score > small_score


def test_csb_zoom_is_deterministic_and_keeps_valid_labels() -> None:
    image = np.full((160, 160, 3), 128, np.uint8)
    boxes = [
        YoloBox(0, 0.35, 0.40, 0.03, 0.03),
        YoloBox(1, 0.70, 0.65, 0.08, 0.08),
    ]
    counts = Counter({0: 500, 1: 8})
    first = csb_zoom_crops(image, boxes, counts, image_token="same.jpg", min_selection_probability=1.0, max_selection_probability=1.0)
    second = csb_zoom_crops(image, boxes, counts, image_token="same.jpg", min_selection_probability=1.0, max_selection_probability=1.0)
    assert len(first) == len(second) == 1
    assert first[0].target_class == second[0].target_class
    assert first[0].target_occupancy == second[0].target_occupancy
    assert np.array_equal(first[0].image, second[0].image)
    assert first[0].boxes == second[0].boxes
    assert all(0 < box.xc < 1 and 0 < box.yc < 1 for box in first[0].boxes)
    assert all(0 < box.width <= 1 and 0 < box.height <= 1 for box in first[0].boxes)


def _tiny_dataset(root: Path) -> Path:
    for directory in ("images", "labels", "splits"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    image = np.full((96, 96, 3), 180, np.uint8)
    cv2.imwrite(str(root / "images" / "0001.jpg"), image)
    (root / "labels" / "0001.txt").write_text(
        "0 0.5 0.5 0.03 0.03\n", encoding="utf-8"
    )
    for split in ("train", "val", "test"):
        (root / "splits" / f"{split}.txt").write_text(
            "../images/0001.jpg\n", encoding="utf-8"
        )
    data = {
        "path": ".",
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "test": "splits/test.txt",
        "nc": 1,
        "names": ["sign"],
    }
    source = root / "data.yaml"
    source.write_text(yaml.safe_dump(data), encoding="utf-8")
    return source


def test_materialized_csb_zoom_only_expands_train(tmp_path: Path) -> None:
    source = _tiny_dataset(tmp_path / "source")
    output = prepare_train_augmentation_dataset(
        source,
        tmp_path / "cache",
        "csb_zoom",
        {"max_crops_per_image": 1, "small_area_threshold": 0.004, "min_selection_probability": 1.0, "max_selection_probability": 1.0},
    )
    cfg = yaml.safe_load(output.read_text(encoding="utf-8"))
    train = (output.parent / cfg["train"]).read_text().splitlines()
    val = (output.parent / cfg["val"]).read_text().splitlines()
    test = (output.parent / cfg["test"]).read_text().splitlines()
    assert len(train) == 2
    assert len(val) == len(test) == 1
    manifest = json.loads((output.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["policy"] == "csb_zoom"
    assert manifest["augmented_train_images"] == 1
    assert manifest["csb_zoom_statistics"]["priority"]["mean"] > 0
