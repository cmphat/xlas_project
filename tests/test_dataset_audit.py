from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.audit import audit_yolo_dataset, parse_yolo_label_file


def _write_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((20, 30, 3), value, dtype=np.uint8))


def _dataset(tmp_path: Path, duplicate: bool = False) -> Path:
    for index, split in enumerate(("train", "val", "test")):
        image_path = tmp_path / "images" / split / f"{split}.jpg"
        _write_image(image_path, 20 if duplicate else 20 + index * 30)
        label_path = tmp_path / "labels" / split / f"{split}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": ["stop"],
            }
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_audit_valid_dataset(tmp_path: Path) -> None:
    report = audit_yolo_dataset(_dataset(tmp_path))
    assert report["valid"] is True
    assert report["splits"]["train"]["image_count"] == 1
    assert report["splits"]["train"]["object_count"] == 1


def test_audit_detects_cross_split_duplicates(tmp_path: Path) -> None:
    report = audit_yolo_dataset(_dataset(tmp_path, duplicate=True))
    assert report["valid"] is False
    assert len(report["duplicate_files_across_splits"]) == 1


def test_label_parser_rejects_out_of_range_box(tmp_path: Path) -> None:
    label = tmp_path / "bad.txt"
    label.write_text("2 0.9 0.5 0.4 0.4\n", encoding="utf-8")
    _, errors = parse_yolo_label_file(label, class_count=1)
    assert any("class_id" in error for error in errors)
    assert any("vượt biên ngang" in error for error in errors)


def test_audit_supports_mixed_image_roots_in_train_list(tmp_path: Path) -> None:
    source = tmp_path / "source"
    cache = tmp_path / "cache"
    splits = tmp_path / "splits"
    for root in (source, cache):
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir(parents=True)
    splits.mkdir()
    for root, name, value in ((source, "source", 20), (cache, "crop", 80)):
        _write_image(root / "images" / f"{name}.jpg", value)
        (root / "labels" / f"{name}.txt").write_text(
            "0 0.5 0.5 0.5 0.5\n", encoding="utf-8"
        )
    (splits / "train.txt").write_text(
        f"{(source / 'images' / 'source.jpg').as_posix()}\n"
        f"{(cache / 'images' / 'crop.jpg').as_posix()}\n",
        encoding="utf-8",
    )
    (splits / "val.txt").write_text(
        f"{(source / 'images' / 'source.jpg').as_posix()}\n", encoding="utf-8"
    )
    data = tmp_path / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "splits/train.txt",
                "val": "splits/val.txt",
                "names": ["sign"],
            }
        ),
        encoding="utf-8",
    )
    report = audit_yolo_dataset(data)
    assert report["splits"]["train"]["image_count"] == 2
    assert not report["splits"]["train"]["missing_labels"]
