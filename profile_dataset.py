"""Profile the downloaded flat VNTS dataset before creating final splits."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import cv2


ROOT = Path(__file__).resolve().parent / "data" / "archive" / "archive"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    class_names = ROOT.joinpath("classes_vie.txt").read_text(encoding="utf-8-sig").splitlines()
    images = sorted(ROOT.joinpath("images").glob("*.jpg"))
    class_counts: Counter[int] = Counter()
    dimensions: Counter[str] = Counter()
    widths: list[float] = []
    heights: list[float] = []
    invalid: list[str] = []
    empty_labels: list[str] = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            invalid.append(str(image_path))
            continue
        height, width = image.shape[:2]
        dimensions[f"{width}x{height}"] += 1
        label_path = ROOT / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            invalid.append(str(label_path))
            continue
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not lines:
            empty_labels.append(image_path.name)
        for line_number, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) != 5:
                invalid.append(f"{label_path}:{line_number}")
                continue
            class_id = int(parts[0])
            x_center, y_center, box_width, box_height = map(float, parts[1:])
            if not 0 <= class_id < len(class_names) or not all(
                0 <= value <= 1 for value in (x_center, y_center, box_width, box_height)
            ):
                invalid.append(f"{label_path}:{line_number}")
                continue
            class_counts[class_id] += 1
            widths.append(box_width * width)
            heights.append(box_height * height)

    objects = len(widths)
    profile = {
        "image_count": len(images),
        "object_count": objects,
        "class_count": len(class_names),
        "dimensions": dict(dimensions.most_common()),
        "empty_label_images": len(empty_labels),
        "invalid_items": invalid,
        "box_width_px": {"min": min(widths), "mean": sum(widths) / objects, "max": max(widths)},
        "box_height_px": {"min": min(heights), "mean": sum(heights) / objects, "max": max(heights)},
        "small_object_percent": 100 * sum(w < 32 or h < 32 for w, h in zip(widths, heights, strict=True)) / objects,
        "very_small_object_percent": 100 * sum(w < 16 or h < 16 for w, h in zip(widths, heights, strict=True)) / objects,
        "class_distribution": [
            {"class_id": index, "name": class_names[index], "instances": class_counts[index]}
            for index in range(len(class_names))
        ],
    }
    output = Path(__file__).resolve().parent / "outputs" / "metrics" / "dataset_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(profile, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
