"""Deterministic train-only augmentations for small/rare traffic signs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    xc: float
    yc: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height


def read_yolo_boxes(path: str | Path) -> list[YoloBox]:
    boxes: list[YoloBox] = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        parts = raw.split()
        if len(parts) != 5:
            raise ValueError(f"Nhãn không đúng YOLO detection: {path}")
        class_id = int(parts[0])
        xc, yc, width, height = map(float, parts[1:])
        boxes.append(YoloBox(class_id, xc, yc, width, height))
    return boxes


def class_counts(label_paths: Iterable[Path]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for label in label_paths:
        counts.update(box.class_id for box in read_yolo_boxes(label))
    return counts


def _crop_window(
    box: YoloBox,
    image_width: int,
    image_height: int,
    *,
    context_scale: float,
    min_crop_fraction: float,
    max_crop_fraction: float,
    jitter_fraction: float,
    token: str,
) -> tuple[int, int, int, int]:
    box_width = box.width * image_width
    box_height = box.height * image_height
    side = max(
        max(box_width, box_height) * context_scale,
        min(image_width, image_height) * min_crop_fraction,
    )
    side = min(side, min(image_width, image_height) * max_crop_fraction)
    side = max(32.0, min(side, float(min(image_width, image_height))))
    digest = sha256(token.encode("utf-8")).digest()
    jitter_x = (digest[0] / 255.0 * 2.0 - 1.0) * side * jitter_fraction
    jitter_y = (digest[1] / 255.0 * 2.0 - 1.0) * side * jitter_fraction
    center_x = box.xc * image_width + jitter_x
    center_y = box.yc * image_height + jitter_y
    x1 = int(round(center_x - side / 2))
    y1 = int(round(center_y - side / 2))
    x1 = min(max(0, x1), max(0, image_width - int(round(side))))
    y1 = min(max(0, y1), max(0, image_height - int(round(side))))
    x2 = min(image_width, x1 + int(round(side)))
    y2 = min(image_height, y1 + int(round(side)))
    return x1, y1, x2, y2


def _boxes_in_crop(
    boxes: list[YoloBox],
    crop: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    min_visibility: float,
) -> list[YoloBox]:
    x1, y1, x2, y2 = crop
    crop_width = x2 - x1
    crop_height = y2 - y1
    output: list[YoloBox] = []
    for box in boxes:
        bx1 = (box.xc - box.width / 2) * image_width
        by1 = (box.yc - box.height / 2) * image_height
        bx2 = (box.xc + box.width / 2) * image_width
        by2 = (box.yc + box.height / 2) * image_height
        ix1, iy1 = max(bx1, x1), max(by1, y1)
        ix2, iy2 = min(bx2, x2), min(by2, y2)
        intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        original_area = max(1e-9, (bx2 - bx1) * (by2 - by1))
        if intersection / original_area < min_visibility:
            continue
        clipped_x1, clipped_y1 = max(bx1, x1), max(by1, y1)
        clipped_x2, clipped_y2 = min(bx2, x2), min(by2, y2)
        width = (clipped_x2 - clipped_x1) / crop_width
        height = (clipped_y2 - clipped_y1) / crop_height
        if width <= 0 or height <= 0:
            continue
        normalized_x1 = (clipped_x1 - x1) / crop_width
        normalized_y1 = (clipped_y1 - y1) / crop_height
        normalized_x2 = (clipped_x2 - x1) / crop_width
        normalized_y2 = (clipped_y2 - y1) / crop_height
        # Keep a tiny interior margin so decimal serialization cannot turn an
        # exact boundary into x2/y2 > 1 due to rounding.
        margin = 1e-6
        normalized_x1 = float(np.clip(normalized_x1, margin, 1.0 - margin))
        normalized_y1 = float(np.clip(normalized_y1, margin, 1.0 - margin))
        normalized_x2 = float(np.clip(normalized_x2, margin, 1.0 - margin))
        normalized_y2 = float(np.clip(normalized_y2, margin, 1.0 - margin))
        width = normalized_x2 - normalized_x1
        height = normalized_y2 - normalized_y1
        if width <= 0 or height <= 0:
            continue
        output.append(
            YoloBox(
                class_id=box.class_id,
                xc=(normalized_x1 + normalized_x2) / 2,
                yc=(normalized_y1 + normalized_y2) / 2,
                width=width,
                height=height,
            )
        )
    return output


def object_centric_crops(
    image: np.ndarray,
    boxes: list[YoloBox],
    counts: Counter[int],
    *,
    image_token: str,
    max_box_area: float = 0.02,
    rare_class_max_instances: int = 40,
    max_crops_per_image: int = 2,
    context_scale: float = 6.0,
    min_crop_fraction: float = 0.32,
    max_crop_fraction: float = 0.80,
    jitter_fraction: float = 0.08,
    min_visibility: float = 0.60,
) -> list[tuple[np.ndarray, list[YoloBox]]]:
    """Create deterministic crops centred on small or rare training objects.

    Geometry and labels are transformed together. No validation/test image is
    accepted by this function's caller, preventing split leakage.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image phải là BGR HxWx3.")
    candidates = [
        (index, box)
        for index, box in enumerate(boxes)
        if box.area <= max_box_area or counts[box.class_id] <= rare_class_max_instances
    ]
    candidates.sort(key=lambda item: (item[1].area, counts[item[1].class_id], item[0]))
    height, width = image.shape[:2]
    crops: list[tuple[np.ndarray, list[YoloBox]]] = []
    for index, target in candidates[:max_crops_per_image]:
        window = _crop_window(
            target,
            width,
            height,
            context_scale=context_scale,
            min_crop_fraction=min_crop_fraction,
            max_crop_fraction=max_crop_fraction,
            jitter_fraction=jitter_fraction,
            token=f"{image_token}:{index}",
        )
        transformed = _boxes_in_crop(boxes, window, width, height, min_visibility)
        if not transformed:
            continue
        x1, y1, x2, y2 = window
        crops.append((image[y1:y2, x1:x2].copy(), transformed))
    return crops


def serialize_yolo_boxes(boxes: list[YoloBox]) -> str:
    return "".join(
        f"{box.class_id} {box.xc:.8f} {box.yc:.8f} "
        f"{box.width:.8f} {box.height:.8f}\n"
        for box in boxes
    )

