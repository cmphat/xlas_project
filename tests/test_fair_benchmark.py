import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.evaluation.fair_benchmark import (
    dataset_fingerprint,
    prepare_variant_dataset,
    prepare_train_augmentation_dataset,
    summarize_results,
)


def _dataset(tmp_path: Path) -> Path:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    splits = tmp_path / "splits"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    splits.mkdir(parents=True)
    for index, value in enumerate((20, 180), start=1):
        cv2.imwrite(str(images / f"{index:04}.jpg"), np.full((16, 16, 3), value, np.uint8))
        (labels / f"{index:04}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    for split in ("train", "val", "test"):
        (splits / f"{split}.txt").write_text("../images/0001.jpg\n../images/0002.jpg\n")
    data = {"path": ".", "train": "splits/train.txt", "val": "splits/val.txt", "test": "splits/test.txt", "nc": 1, "names": ["sign"]}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_materialized_variant_preserves_split_and_labels(tmp_path: Path) -> None:
    source = _dataset(tmp_path / "source")
    output = prepare_variant_dataset(source, tmp_path / "cache", "fixed_clahe")
    assert output.is_file()
    assert (output.parent / "labels" / "0001.txt").read_text() == "0 0.5 0.5 0.5 0.5\n"
    split_lines = (output.parent / "splits" / "test.txt").read_text().splitlines()
    assert all(Path(line).is_absolute() for line in split_lines)
    assert [Path(line).name for line in split_lines] == ["0001.png", "0002.png"]
    manifest = json.loads((output.parent / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["images"] == 2
    assert manifest["source_fingerprint"] == dataset_fingerprint(source)


def test_summary_uses_paired_seed_delta() -> None:
    rows = [
        {"experiment": "baseline_960", "seed": 42, "precision": .8, "recall": .8, "map50": .9, "map50_95": .70},
        {"experiment": "baseline_960", "seed": 123, "precision": .8, "recall": .8, "map50": .9, "map50_95": .72},
        {"experiment": "fixed_clahe_960", "seed": 42, "precision": .8, "recall": .8, "map50": .9, "map50_95": .73},
        {"experiment": "fixed_clahe_960", "seed": 123, "precision": .8, "recall": .8, "map50": .9, "map50_95": .74},
    ]
    result = {row["experiment"]: row for row in summarize_results(rows)}
    assert result["baseline_960"]["map50_95_mean"] == .71
    assert abs(result["fixed_clahe_960"]["map50_95_delta_vs_baseline"] - .025) < 1e-9


def test_object_crops_only_expand_train_split(tmp_path: Path) -> None:
    source = _dataset(tmp_path / "source")
    output = prepare_train_augmentation_dataset(
        source,
        tmp_path / "cache",
        "object_crops",
        {
            "max_box_area": 1.0,
            "rare_class_max_instances": 999,
            "max_crops_per_image": 1,
            "min_crop_fraction": 0.5,
        },
    )
    prepared = yaml.safe_load(output.read_text(encoding="utf-8"))
    root = output.parent
    train = (root / prepared["train"]).read_text().splitlines()
    val = (root / prepared["val"]).read_text().splitlines()
    test = (root / prepared["test"]).read_text().splitlines()
    assert len(train) == 4
    assert len(val) == 2
    assert len(test) == 2
    assert any(Path(path).name.startswith("crop_") for path in train)
