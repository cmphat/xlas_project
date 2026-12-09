"""YOLO dataset integrity and leakage audit for criterion M-2.1."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2

from src.models.yolo import load_yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _dataset_root(data_yaml: Path, config: dict[str, Any]) -> Path:
    configured = config.get("path")
    if configured is None:
        return data_yaml.parent
    root = Path(str(configured)).expanduser()
    if not root.is_absolute():
        root = data_yaml.parent / root
    return root.resolve()


def _resolve_split(root: Path, value: Any, split: str) -> tuple[Path, list[Path]]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Split '{split}' phải là đường dẫn thư mục.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if path.is_dir():
        images = sorted(
            item for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
        return path, images
    if path.is_file() and path.suffix.lower() == ".txt":
        images = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            image_path = Path(line.strip()).expanduser()
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            images.append(image_path.resolve())
        return root / "images", sorted(images)
    raise ValueError(f"Split '{split}' phải là thư mục hoặc file .txt: {path}")


def _label_path(image_path: Path, image_root: Path) -> Path:
    try:
        relative = image_path.relative_to(image_root)
    except ValueError:
        # Generated train splits may mix immutable source images with images
        # from an augmentation cache. Resolve the label beside each image's
        # own nearest `images` directory instead of assuming one common root.
        image_parts = list(image_path.parts)
        if "images" not in image_parts:
            raise ValueError(f"Không suy ra được thư mục labels cho: {image_path}")
        position = len(image_parts) - 1 - image_parts[::-1].index("images")
        image_parts[position] = "labels"
        return Path(*image_parts).with_suffix(".txt")
    root_parts = list(image_root.parts)
    if "images" in root_parts:
        position = len(root_parts) - 1 - root_parts[::-1].index("images")
        root_parts[position] = "labels"
        label_root = Path(*root_parts)
    else:
        label_root = image_root.parent / "labels" / image_root.name
    return (label_root / relative).with_suffix(".txt")


def parse_yolo_label_file(
    label_path: str | Path, class_count: int
) -> tuple[Counter[int], list[str]]:
    """Validate class IDs and normalized ``class xc yc w h`` annotations."""
    path = Path(label_path)
    counts: Counter[int] = Counter()
    errors: list[str] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{path}:{line_number}: cần đúng 5 giá trị")
            continue
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError:
            errors.append(f"{path}:{line_number}: giá trị không phải số")
            continue
        if not 0 <= class_id < class_count:
            errors.append(f"{path}:{line_number}: class_id={class_id} ngoài phạm vi")
        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            errors.append(f"{path}:{line_number}: tọa độ phải nằm trong [0,1]")
        if width <= 0 or height <= 0:
            errors.append(f"{path}:{line_number}: width/height phải > 0")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            errors.append(f"{path}:{line_number}: bbox vượt biên ngang")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            errors.append(f"{path}:{line_number}: bbox vượt biên dọc")
        counts[class_id] += 1
    return counts, errors


def audit_yolo_dataset(data_yaml: str | Path) -> dict[str, Any]:
    """Audit image/label pairs, class balance, corruption, and exact duplicates."""
    yaml_path = Path(data_yaml).expanduser().resolve()
    config = load_yaml(yaml_path)
    names = config.get("names")
    if isinstance(names, list):
        class_names = {index: str(name) for index, name in enumerate(names)}
    elif isinstance(names, dict):
        class_names = {int(index): str(name) for index, name in names.items()}
    else:
        raise ValueError("data.yaml cần names dạng list hoặc mapping.")
    if not class_names:
        raise ValueError("data.yaml chưa có class names.")

    root = _dataset_root(yaml_path, config)
    split_names = [name for name in ("train", "val", "test") if name in config]
    if "train" not in split_names or "val" not in split_names:
        raise ValueError("data.yaml bắt buộc có train và val.")

    report: dict[str, Any] = {
        "data_yaml": str(yaml_path),
        "class_names": class_names,
        "splits": {},
        "errors": [],
        "warnings": [],
        "duplicate_files_across_splits": [],
    }
    hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for split in split_names:
        image_root, images = _resolve_split(root, config[split], split)
        class_counts: Counter[int] = Counter()
        missing_labels: list[str] = []
        unreadable_images: list[str] = []
        invalid_annotations: list[str] = []
        dimensions: list[tuple[int, int]] = []

        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                unreadable_images.append(str(image_path))
            else:
                dimensions.append((int(image.shape[1]), int(image.shape[0])))
            digest = sha256(image_path.read_bytes()).hexdigest()
            hashes[digest].append((split, str(image_path)))

            label_path = _label_path(image_path, image_root)
            if not label_path.is_file():
                missing_labels.append(str(label_path))
                continue
            counts, errors = parse_yolo_label_file(label_path, len(class_names))
            class_counts.update(counts)
            invalid_annotations.extend(errors)

        split_report = {
            "image_root": str(image_root),
            "image_count": len(images),
            "object_count": int(sum(class_counts.values())),
            "class_counts": {
                class_names[index]: int(class_counts.get(index, 0))
                for index in sorted(class_names)
            },
            "missing_labels": missing_labels,
            "unreadable_images": unreadable_images,
            "invalid_annotations": invalid_annotations,
            "width_min": min((width for width, _ in dimensions), default=None),
            "width_max": max((width for width, _ in dimensions), default=None),
            "height_min": min((height for _, height in dimensions), default=None),
            "height_max": max((height for _, height in dimensions), default=None),
        }
        report["splits"][split] = split_report
        report["errors"].extend(missing_labels)
        report["errors"].extend(unreadable_images)
        report["errors"].extend(invalid_annotations)
        if len(images) == 0:
            report["errors"].append(f"Split '{split}' không có ảnh.")

    for occurrences in hashes.values():
        involved_splits = {split for split, _ in occurrences}
        if len(involved_splits) > 1:
            report["duplicate_files_across_splits"].append(
                {"splits": sorted(involved_splits), "files": [path for _, path in occurrences]}
            )
    if report["duplicate_files_across_splits"]:
        report["errors"].append("Phát hiện ảnh trùng byte giữa các split.")

    report["valid"] = len(report["errors"]) == 0
    return report
