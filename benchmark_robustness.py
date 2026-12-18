"""Evaluate one YOLO checkpoint on controlled corruptions of a fixed split.

The script never changes the original dataset.  It builds a deterministic cache,
updates boxes for rotations, evaluates every condition, and reports degradation
against the clean split for rubric item P-2.5.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

from src.evaluation.fair_benchmark import extract_ultralytics_metrics
from src.evaluation.robustness import (
    compute_metric_degradation,
    generate_stress_variants,
    transform_boxes_xyxy,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark robustness toàn split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="dataset/prepared/data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", default="outputs/benchmarks/robustness")
    parser.add_argument("--cache-dir", default="dataset/robustness_cache")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--conditions", nargs="*", help="Bỏ trống để chạy tất cả.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args(argv)


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def read_split(data_yaml: Path, split: str) -> tuple[dict[str, Any], list[Path]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root_value = Path(str(cfg.get("path", ".")))
    root = root_value if root_value.is_absolute() else (data_yaml.parent / root_value)
    root = root.resolve()
    split_value = cfg.get(split)
    if not isinstance(split_value, str):
        raise ValueError(f"Split {split} phải trỏ tới một file .txt.")
    split_file = Path(split_value)
    split_file = split_file if split_file.is_absolute() else root / split_file
    lines = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    images = []
    for line in lines:
        image = Path(line)
        images.append((split_file.parent / image).resolve() if not image.is_absolute() else image.resolve())
    return cfg, images


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    indexes = [index for index, part in enumerate(parts) if part == "images"]
    if not indexes:
        raise ValueError(f"Đường dẫn ảnh không chứa thư mục images: {image}")
    parts[indexes[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(path: Path, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    labels: list[tuple[int, np.ndarray]] = []
    if not path.is_file():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 5:
            continue
        cls, cx, cy, bw, bh = int(float(values[0])), *map(float, values[1:5])
        labels.append(
            (
                cls,
                np.array(
                    [
                        (cx - bw / 2) * width,
                        (cy - bh / 2) * height,
                        (cx + bw / 2) * width,
                        (cy + bh / 2) * height,
                    ],
                    dtype=np.float32,
                ),
            )
        )
    return labels


def write_labels(
    destination: Path,
    labels: list[tuple[int, np.ndarray]],
    width: int,
    height: int,
    matrix: np.ndarray | None,
) -> None:
    rows: list[str] = []
    for cls, box in labels:
        transformed = box.reshape(1, 4)
        if matrix is not None:
            transformed = transform_boxes_xyxy(transformed, matrix, width, height)
            if len(transformed) == 0:
                continue
        x1, y1, x2, y2 = transformed[0]
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        rows.append(f"{cls} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def prepare_conditions(
    data_yaml: Path,
    split: str,
    cache: Path,
    config: dict[str, Any],
    seed: int,
    selected: set[str] | None,
) -> dict[str, Path]:
    source_cfg, images = read_split(data_yaml, split)
    if not images:
        raise ValueError(f"Split {split} rỗng.")
    sample = cv2.imread(str(images[0]))
    if sample is None:
        raise OSError(f"Không đọc được ảnh: {images[0]}")
    names = list(generate_stress_variants(sample, config, seed))
    if selected is not None:
        unknown = selected.difference(names)
        if unknown:
            raise ValueError(f"Condition không hợp lệ: {sorted(unknown)}")
        names = [name for name in names if name in selected]

    outputs: dict[str, Path] = {"clean": data_yaml}
    for name in names:
        condition_root = cache / split / name
        marker = condition_root / "complete.json"
        output_yaml = condition_root / "data.yaml"
        if marker.is_file() and output_yaml.is_file():
            outputs[name] = output_yaml
            continue
        image_dir = condition_root / "images"
        label_dir = condition_root / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        split_lines: list[str] = []
        for index, source_image in enumerate(images):
            image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Không đọc được ảnh: {source_image}")
            variant = generate_stress_variants(image, config, seed + index)[name]
            image_name = f"{index:06d}_{source_image.name}"
            destination_image = image_dir / image_name
            if not cv2.imwrite(str(destination_image), variant.image):
                raise OSError(f"Không ghi được ảnh: {destination_image}")
            height, width = image.shape[:2]
            labels = read_labels(label_path(source_image), width, height)
            write_labels(label_dir / Path(image_name).with_suffix(".txt"), labels, width, height, variant.transform_matrix)
            split_lines.append(destination_image.resolve().as_posix())
        splits = condition_root / "splits"
        splits.mkdir(exist_ok=True)
        (splits / f"{split}.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")
        generated_cfg = {
            "path": condition_root.resolve().as_posix(),
            "train": f"splits/{split}.txt",
            "val": f"splits/{split}.txt",
            "test": f"splits/{split}.txt",
            "nc": source_cfg["nc"],
            "names": source_cfg["names"],
        }
        output_yaml.write_text(yaml.safe_dump(generated_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        marker.write_text(json.dumps({"images": len(images), "seed": seed, "condition": name}, indent=2), encoding="utf-8")
        outputs[name] = output_yaml
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    data_yaml, checkpoint = resolve(args.data), resolve(args.checkpoint)
    output_dir, cache_dir = resolve(args.output_dir), resolve(args.cache_dir)
    project_cfg_path = resolve(args.config)
    project_cfg = yaml.safe_load(project_cfg_path.read_text(encoding="utf-8")) if project_cfg_path.is_file() else {}
    conditions = prepare_conditions(
        data_yaml,
        args.split,
        cache_dir,
        dict(project_cfg.get("robustness", {})),
        args.seed,
        set(args.conditions) if args.conditions else None,
    )
    if args.prepare_only:
        print(f"Đã chuẩn bị {len(conditions) - 1} condition tại {cache_dir}")
        return 0
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint}")
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(checkpoint))
    metrics_by_condition: dict[str, dict[str, float]] = {}
    for condition, condition_yaml in conditions.items():
        print(f"EVAL robustness: {condition}")
        kwargs: dict[str, Any] = {
            "data": str(condition_yaml),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": 1,
            "conf": 0.001,
            "iou": 0.70,
            "max_det": 300,
            "project": str(output_dir / "predictions"),
            "name": condition,
            "exist_ok": True,
            "plots": True,
        }
        if args.device is not None:
            kwargs["device"] = args.device
        metrics_by_condition[condition] = extract_ultralytics_metrics(model.val(**kwargs))
    degradation = compute_metric_degradation(metrics_by_condition["clean"], {k: v for k, v in metrics_by_condition.items() if k != "clean"})
    (output_dir / "metrics.json").write_text(json.dumps(metrics_by_condition, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "degradation.json").write_text(json.dumps(degradation, ensure_ascii=False, indent=2), encoding="utf-8")
    if degradation:
        with (output_dir / "degradation.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(degradation[0]))
            writer.writeheader()
            writer.writerows(degradation)
    print(f"Hoàn tất P-2.5: {output_dir / 'degradation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
