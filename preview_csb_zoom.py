"""Render annotated CSB-Zoom crops before spending GPU time."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np
import yaml

from src.data.train_augmentation import class_counts, csb_zoom_crops, read_yolo_boxes


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo preview có nhãn cho CSB-Zoom.")
    parser.add_argument("--data", default="dataset/prepared/data.yaml")
    parser.add_argument("--config", default="configs/csb_zoom_models.yaml")
    parser.add_argument("--samples", type=int, default=36)
    parser.add_argument("--output-dir", default="outputs/figures/csb_zoom_preview")
    return parser.parse_args(argv)


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def split_images(data_yaml: Path) -> list[Path]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(str(data.get("path", ".")))
    root = root if root.is_absolute() else data_yaml.parent / root
    split_file = Path(str(data["train"]))
    split_file = split_file if split_file.is_absolute() else root / split_file
    result = []
    for line in split_file.read_text(encoding="utf-8-sig").splitlines():
        value = Path(line.strip())
        if not line.strip():
            continue
        result.append((value if value.is_absolute() else split_file.parent / value).resolve())
    return result


def label_path(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def annotate(image: np.ndarray, boxes: list) -> np.ndarray:
    output = image.copy()
    height, width = output.shape[:2]
    for box in boxes:
        x1 = int((box.xc - box.width / 2) * width)
        y1 = int((box.yc - box.height / 2) * height)
        x2 = int((box.xc + box.width / 2) * width)
        y2 = int((box.yc + box.height / 2) * height)
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, str(box.class_id), (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.samples <= 0:
        raise ValueError("samples phải lớn hơn 0.")
    data_yaml, config_path = resolve(args.data), resolve(args.config)
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = split_images(data_yaml)
    images.sort(key=lambda path: sha256(path.name.encode("utf-8")).hexdigest())
    labels = [label_path(image) for image in images]
    counts = class_counts(labels)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    policy = dict(cfg["benchmark"]["train_augmentation"]["csb_zoom"])
    tiles: list[np.ndarray] = []
    records: list[dict[str, float | int | str]] = []
    for image_path, labels_path in zip(images, labels, strict=True):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Không đọc được ảnh: {image_path}")
        for sample in csb_zoom_crops(image, read_yolo_boxes(labels_path), counts, image_token=image_path.name, **policy):
            rendered = annotate(sample.image, sample.boxes)
            index = len(tiles)
            destination = output_dir / f"sample_{index:03d}_class_{sample.target_class}.jpg"
            cv2.imwrite(str(destination), rendered)
            tiles.append(cv2.resize(rendered, (320, 320), interpolation=cv2.INTER_AREA))
            records.append(
                {
                    "file": str(destination),
                    "source": str(image_path),
                    "target_class": sample.target_class,
                    "source_area": sample.source_area,
                    "priority": sample.priority,
                    "size_score": sample.size_score,
                    "rarity_score": sample.rarity_score,
                    "selection_probability": sample.selection_probability,
                    "target_occupancy": sample.target_occupancy,
                }
            )
            if len(tiles) >= args.samples:
                break
        if len(tiles) >= args.samples:
            break
    if not tiles:
        raise RuntimeError("Không tạo được crop; hãy kiểm tra ngưỡng và nhãn.")
    columns = min(6, len(tiles))
    rows = []
    blank = np.full_like(tiles[0], 32)
    for start in range(0, len(tiles), columns):
        group = tiles[start : start + columns]
        rows.append(np.hstack(group + [blank] * (columns - len(group))))
    contact_sheet = np.vstack(rows)
    cv2.imwrite(str(output_dir / "contact_sheet.jpg"), contact_sheet)
    (output_dir / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã tạo {len(records)} preview: {output_dir / 'contact_sheet.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
