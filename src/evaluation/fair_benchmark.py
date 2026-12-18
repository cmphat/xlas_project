"""Reproducible YOLO ablation benchmark on one immutable dataset split."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
from typing import Any, Iterable

import cv2
import yaml

from src.models.yolo import load_yaml, validate_dataset_yaml
from src.data.train_augmentation import (
    class_counts,
    csb_zoom_crops,
    effective_number_weights,
    object_centric_crops,
    read_yolo_boxes,
    serialize_yolo_boxes,
)
from src.preprocessing.adaptive import create_ablation_variants


PREPROCESSING_VARIANTS = {
    "baseline",
    "fixed_clahe",
    "adaptive_gamma",
    "adaptive_gamma_clahe",
    "smooth_luminance",
}
METRIC_KEYS = ("precision", "recall", "map50", "map50_95")
TRAIN_AUGMENTATIONS = {"none", "object_crops", "csb_zoom"}


def resolve_path(path: str | Path, root: Path) -> Path:
    value = Path(path).expanduser()
    return (value if value.is_absolute() else root / value).resolve()


def load_benchmark_config(
    path: str | Path,
    project_root: Path,
    data_override: str | Path | None = None,
) -> dict[str, Any]:
    source = resolve_path(path, project_root)
    content = load_yaml(source)
    benchmark = content.get("benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError("Cấu hình thiếu mapping 'benchmark'.")
    for key in ("data", "model", "seeds", "fixed", "evaluation", "experiments"):
        if key not in benchmark:
            raise ValueError(f"Cấu hình benchmark thiếu khóa '{key}'.")
    if data_override is not None:
        benchmark["data"] = str(data_override)
    validate_dataset_yaml(resolve_path(benchmark["data"], project_root))
    names: set[str] = set()
    for experiment in benchmark["experiments"]:
        name = str(experiment.get("name", "")).strip()
        variant = str(experiment.get("preprocessing", "baseline"))
        if not name or name in names:
            raise ValueError("Mỗi experiment phải có name duy nhất và không rỗng.")
        if variant not in PREPROCESSING_VARIANTS:
            raise ValueError(f"Tiền xử lý không hỗ trợ: {variant}")
        train_augmentation = str(experiment.get("train_augmentation", "none"))
        if train_augmentation not in TRAIN_AUGMENTATIONS:
            raise ValueError(f"Train augmentation không hỗ trợ: {train_augmentation}")
        names.add(name)
    benchmark["_config_path"] = str(source)
    return benchmark


def enabled_experiments(
    config: dict[str, Any], selected: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    requested = set(selected or [])
    experiments = [
        item
        for item in config["experiments"]
        if bool(item.get("enabled", True)) or item["name"] in requested
    ]
    if requested:
        experiments = [item for item in experiments if item["name"] in requested]
        missing = requested - {item["name"] for item in experiments}
        if missing:
            raise ValueError("Experiment không tồn tại: " + ", ".join(sorted(missing)))
    return experiments


def _dataset_root(data_yaml: Path, data: dict[str, Any]) -> Path:
    root = Path(str(data.get("path", "."))).expanduser()
    return (root if root.is_absolute() else data_yaml.parent / root).resolve()


def _split_file(data_yaml: Path, data: dict[str, Any], split: str) -> Path:
    value = Path(str(data[split])).expanduser()
    root = _dataset_root(data_yaml, data)
    return (value if value.is_absolute() else root / value).resolve()


def _read_split_images(split_file: Path) -> list[Path]:
    if split_file.suffix.lower() != ".txt":
        raise ValueError("Benchmark hiện yêu cầu train/val/test là file .txt cố định.")
    paths: list[Path] = []
    for line in split_file.read_text(encoding="utf-8-sig").splitlines():
        value = line.strip()
        if not value:
            continue
        path = Path(value)
        paths.append((path if path.is_absolute() else split_file.parent / path).resolve())
    return paths


def split_image_count(data_yaml: str | Path, split: str) -> int:
    source = Path(data_yaml).resolve()
    data = load_yaml(source)
    if split not in data:
        return 0
    return len(_read_split_images(_split_file(source, data, split)))


def dataset_fingerprint(data_yaml: str | Path) -> str:
    """Hash split membership, labels, image sizes, and class mapping."""
    source = Path(data_yaml).resolve()
    data = load_yaml(source)
    digest = hashlib.sha256(source.read_bytes())
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        split_file = _split_file(source, data, split)
        digest.update(split_file.read_bytes())
        for image in _read_split_images(split_file):
            if not image.is_file():
                raise FileNotFoundError(f"Thiếu ảnh trong split: {image}")
            digest.update(str(image.name).encode("utf-8"))
            digest.update(str(image.stat().st_size).encode("ascii"))
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Thiếu nhãn: {label}")
            digest.update(label.read_bytes())
    return digest.hexdigest()


def prepare_variant_dataset(
    source_yaml: str | Path,
    destination_root: str | Path,
    variant: str,
    preprocessing_config: dict[str, Any] | None = None,
    source_fingerprint: str | None = None,
) -> Path:
    """Materialize one deterministic preprocessing variant without changing labels/splits."""
    source_yaml = Path(source_yaml).resolve()
    if variant not in PREPROCESSING_VARIANTS:
        raise ValueError(f"Tiền xử lý không hỗ trợ: {variant}")

    source_data = load_yaml(source_yaml)
    destination = Path(destination_root).resolve() / variant
    output_yaml = destination / "data.yaml"
    fingerprint = source_fingerprint or dataset_fingerprint(source_yaml)
    manifest_path = destination / "manifest.json"
    preprocessing_config = preprocessing_config or {}
    if output_yaml.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format_version") == 2
            and manifest.get("source_fingerprint") == fingerprint
            and manifest.get("preprocessing") == preprocessing_config
        ):
            return output_yaml

    images_dir = destination / "images"
    labels_dir = destination / "labels"
    splits_dir = destination / "splits"
    if variant != "baseline":
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    unique_images: dict[str, Path] = {}
    split_images: dict[str, list[Path]] = {}
    for split in ("train", "val", "test"):
        if split not in source_data:
            continue
        source_split = _split_file(source_yaml, source_data, split)
        split_images[split] = _read_split_images(source_split)
        for image in split_images[split]:
            output_name = f"{image.stem}.png"
            previous = unique_images.get(output_name)
            if previous is not None and previous != image:
                raise ValueError(f"Trùng stem ảnh từ hai đường dẫn: {image.stem}")
            unique_images[output_name] = image

    for split, images in split_images.items():
        if variant == "baseline":
            output_paths = images
        else:
            output_paths = [images_dir / f"{image.stem}.png" for image in images]
        # Ultralytics không resolve '../' theo vị trí file txt. Absolute paths
        # make this generated cache portable across project working directories.
        content = "\n".join(path.resolve().as_posix() for path in output_paths) + "\n"
        (splits_dir / f"{split}.txt").write_text(content, encoding="utf-8")

    for image_name, source_image in sorted(unique_images.items()):
        if variant == "baseline":
            continue
        array = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError(f"Không đọc được ảnh: {source_image}")
        variants, _ = create_ablation_variants(array, preprocessing_config)
        # PNG lossless: không đưa thêm nhiễu JPEG vào biến đang kiểm chứng.
        success, encoded = cv2.imencode(".png", variants[variant])
        if not success:
            raise ValueError(f"Không mã hóa được ảnh: {source_image}")
        (images_dir / image_name).write_bytes(encoded.tobytes())
        source_label = source_image.parent.parent / "labels" / f"{source_image.stem}.txt"
        shutil.copy2(source_label, labels_dir / source_label.name)

    output_data = {
        "path": output_yaml.parent.resolve().as_posix(),
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "test": "splits/test.txt",
        "nc": source_data.get("nc", len(source_data["names"])),
        "names": source_data["names"],
    }
    output_yaml.write_text(
        yaml.safe_dump(output_data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": 2,
                "variant": variant,
                "source_yaml": str(source_yaml),
                "source_fingerprint": fingerprint,
                "preprocessing": preprocessing_config,
                "images": len(unique_images),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_yaml


def prepare_train_augmentation_dataset(
    source_yaml: str | Path,
    destination_root: str | Path,
    policy: str,
    policy_config: dict[str, Any] | None = None,
) -> Path:
    """Materialize train-only samples while preserving validation and test."""
    source_yaml = Path(source_yaml).resolve()
    if policy == "none":
        return source_yaml
    if policy not in TRAIN_AUGMENTATIONS:
        raise ValueError(f"Train augmentation không hỗ trợ: {policy}")
    config = dict(policy_config or {})
    fingerprint = dataset_fingerprint(source_yaml)
    destination = Path(destination_root).resolve() / policy
    output_yaml = destination / "data.yaml"
    manifest_path = destination / "manifest.json"
    if output_yaml.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format_version") == 3
            and manifest.get("source_fingerprint") == fingerprint
            and manifest.get("config") == config
        ):
            return output_yaml

    data = load_yaml(source_yaml)
    train_images = _read_split_images(_split_file(source_yaml, data, "train"))
    label_paths = [
        image.parent.parent / "labels" / f"{image.stem}.txt" for image in train_images
    ]
    counts = class_counts(label_paths)
    images_dir = destination / "images"
    labels_dir = destination / "labels"
    splits_dir = destination / "splits"
    for directory in (images_dir, labels_dir, splits_dir):
        directory.mkdir(parents=True, exist_ok=True)

    augmented_images: list[Path] = []
    selected_by_class: Counter[int] = Counter()
    csb_records: list[dict[str, float | int]] = []
    for image_path, label_path in zip(train_images, label_paths, strict=True):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Không đọc được ảnh train: {image_path}")
        boxes = read_yolo_boxes(label_path)
        if policy == "csb_zoom":
            samples = csb_zoom_crops(
                image,
                boxes,
                counts,
                image_token=image_path.name,
                **config,
            )
            crops = [(sample.image, sample.boxes) for sample in samples]
            for sample in samples:
                selected_by_class[sample.target_class] += 1
                csb_records.append(
                    {
                        "target_class": sample.target_class,
                        "source_area": sample.source_area,
                        "priority": sample.priority,
                        "size_score": sample.size_score,
                        "rarity_score": sample.rarity_score,
                        "selection_probability": sample.selection_probability,
                        "target_occupancy": sample.target_occupancy,
                    }
                )
        else:
            crops = object_centric_crops(
                image,
                boxes,
                counts,
                image_token=image_path.name,
                **config,
            )
        for crop_index, (crop, crop_boxes) in enumerate(crops):
            name = f"crop_{image_path.stem}_{crop_index:02d}"
            output_image = images_dir / f"{name}.png"
            success, encoded = cv2.imencode(".png", crop)
            if not success:
                raise ValueError(f"Không mã hóa được crop: {image_path}")
            output_image.write_bytes(encoded.tobytes())
            (labels_dir / f"{name}.txt").write_text(
                serialize_yolo_boxes(crop_boxes), encoding="utf-8"
            )
            augmented_images.append(output_image)

    split_images: dict[str, list[Path]] = {}
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        images = _read_split_images(_split_file(source_yaml, data, split))
        if split == "train":
            images = images + augmented_images
        split_images[split] = images
        (splits_dir / f"{split}.txt").write_text(
            "\n".join(path.resolve().as_posix() for path in images) + "\n",
            encoding="utf-8",
        )

    output_yaml.write_text(
        yaml.safe_dump(
            {
                "path": output_yaml.parent.resolve().as_posix(),
                "train": "splits/train.txt",
                "val": "splits/val.txt",
                "test": "splits/test.txt",
                "nc": data.get("nc", len(data["names"])),
                "names": data["names"],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "format_version": 3,
                "policy": policy,
                "source_yaml": str(source_yaml),
                "source_fingerprint": fingerprint,
                "config": config,
                "original_train_images": len(train_images),
                "augmented_train_images": len(augmented_images),
                "val_images": len(split_images.get("val", [])),
                "test_images": len(split_images.get("test", [])),
                "class_instance_counts": dict(sorted(counts.items())),
                "effective_class_weights": (
                    dict(
                        sorted(
                            effective_number_weights(
                                counts, float(config.get("beta", 0.999))
                            ).items()
                        )
                    )
                    if policy == "csb_zoom"
                    else None
                ),
                "selected_crops_by_class": dict(sorted(selected_by_class.items())),
                "csb_zoom_statistics": (
                    {
                        key: {
                            "min": min(float(row[key]) for row in csb_records),
                            "mean": sum(float(row[key]) for row in csb_records)
                            / len(csb_records),
                            "max": max(float(row[key]) for row in csb_records),
                        }
                        for key in (
                            "source_area",
                            "priority",
                            "size_score",
                            "rarity_score",
                            "selection_probability",
                            "target_occupancy",
                        )
                    }
                    if csb_records
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_yaml


def extract_ultralytics_metrics(results: Any) -> dict[str, Any]:
    box = results.box
    speed = getattr(results, "speed", {}) or {}
    names = getattr(results, "names", {}) or {}
    raw_per_class = getattr(box, "maps", None)
    per_class_values = [] if raw_per_class is None else list(raw_per_class)
    per_class = {
        str(names.get(index, index) if isinstance(names, dict) else names[index]): float(value)
        for index, value in enumerate(per_class_values)
    }
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "map75": float(getattr(box, "map75", 0.0)),
        "macro_per_class_map50_95": (
            sum(per_class.values()) / len(per_class) if per_class else 0.0
        ),
        "per_class_map50_95": per_class,
        "speed_ms_per_image": {str(key): float(value) for key, value in speed.items()},
    }


def summarize_results(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate complete test records by experiment and compute paired baseline deltas."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["experiment"], []).append(record)
    summary: list[dict[str, Any]] = []
    for name, rows in sorted(groups.items()):
        item: dict[str, Any] = {"experiment": name, "runs": len(rows)}
        for key in METRIC_KEYS:
            values = [float(row[key]) for row in rows]
            item[f"{key}_mean"] = mean(values)
            item[f"{key}_std"] = stdev(values) if len(values) > 1 else 0.0
        baseline_name = str(rows[0].get("baseline_experiment", "baseline_960"))
        baseline_by_seed = {
            int(row["seed"]): row for row in groups.get(baseline_name, [])
        }
        deltas = [
            float(row["map50_95"])
            - float(baseline_by_seed[int(row["seed"])]["map50_95"])
            for row in rows
            if name != baseline_name and int(row["seed"]) in baseline_by_seed
        ]
        item["baseline_experiment"] = baseline_name
        item["map50_95_delta_vs_baseline"] = mean(deltas) if deltas else 0.0
        times = [
            float(row["training_seconds"])
            for row in rows
            if row.get("training_seconds") not in (None, "")
        ]
        item["training_hours_mean"] = mean(times) / 3600.0 if times else 0.0
        item["train_images"] = int(rows[0].get("train_images", 0))
        summary.append(item)
    return summary


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
