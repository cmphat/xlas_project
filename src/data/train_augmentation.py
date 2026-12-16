"""Deterministic train-only augmentations for small/rare traffic signs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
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


@dataclass(frozen=True)
class CsbZoomSample:
    """One CSB-Zoom crop and the evidence needed for the manifest."""

    image: np.ndarray
    boxes: list[YoloBox]
    target_class: int
    source_area: float
    priority: float
    size_score: float
    rarity_score: float
    selection_probability: float
    target_occupancy: float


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


def effective_number_weights(
    counts: Counter[int], beta: float = 0.999
) -> dict[int, float]:
    """Return inverse effective-number class weights normalized to mean one."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta phải nằm trong [0, 1).")
    if not counts:
        return {}
    raw: dict[int, float] = {}
    for class_id, count in counts.items():
        if count <= 0:
            raise ValueError("Số instance mỗi lớp phải lớn hơn 0.")
        raw[class_id] = (1.0 - beta) / (1.0 - beta**count) if beta else 1.0
    average = sum(raw.values()) / len(raw)
    return {class_id: value / average for class_id, value in raw.items()}


def csb_zoom_priority(
    box: YoloBox,
    counts: Counter[int],
    *,
    beta: float = 0.999,
    small_area_threshold: float = 0.004,
    minimum_area: float = 1e-6,
    size_weight: float = 0.60,
) -> tuple[float, float, float]:
    """Compute combined priority, normalized size score and rarity score."""
    if not 0.0 <= size_weight <= 1.0:
        raise ValueError("size_weight phải nằm trong [0, 1].")
    if not 0.0 < minimum_area < small_area_threshold < 1.0:
        raise ValueError("Cần 0 < minimum_area < small_area_threshold < 1.")
    weights = effective_number_weights(counts, beta)
    if box.class_id not in weights:
        raise ValueError(f"Không có thống kê cho class {box.class_id}.")
    values = list(weights.values())
    spread = max(values) - min(values)
    rarity = (weights[box.class_id] - min(values)) / spread if spread > 1e-12 else 0.0
    clipped_area = max(minimum_area, box.area)
    size = float(
        np.clip(
            math.log(small_area_threshold / clipped_area)
            / math.log(small_area_threshold / minimum_area),
            0.0,
            1.0,
        )
    )
    priority = size_weight * size + (1.0 - size_weight) * rarity
    return priority, size, rarity


def _uniform_from_token(token: str, offset: int = 0) -> float:
    digest = sha256(token.encode("utf-8")).digest()
    start = offset % (len(digest) - 7)
    integer = int.from_bytes(digest[start : start + 8], "big")
    return (integer + 0.5) / (2**64)


def _weighted_candidate_order(
    candidates: list[tuple[int, YoloBox, float, float, float]],
    *,
    token: str,
    temperature: float,
) -> list[tuple[int, YoloBox, float, float, float]]:
    """Deterministic Gumbel-top-k draw from softmax(priority / temperature)."""
    if temperature <= 0:
        raise ValueError("temperature phải lớn hơn 0.")
    ranked = []
    for index, box, priority, size, rarity in candidates:
        uniform = float(
            np.clip(_uniform_from_token(f"{token}:{index}:gumbel"), 1e-12, 1 - 1e-12)
        )
        gumbel = -math.log(-math.log(uniform))
        ranked.append(
            (priority / temperature + gumbel, index, box, priority, size, rarity)
        )
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [
        (index, box, priority, size, rarity)
        for _, index, box, priority, size, rarity in ranked
    ]


def _occupancy_crop_window(
    box: YoloBox,
    image_width: int,
    image_height: int,
    *,
    target_occupancy: float,
    min_crop_fraction: float,
    max_crop_fraction: float,
    jitter_fraction: float,
    token: str,
) -> tuple[int, int, int, int]:
    if not 0 < target_occupancy < 1:
        raise ValueError("target_occupancy phải nằm trong (0, 1).")
    box_width = box.width * image_width
    box_height = box.height * image_height
    box_area = max(1.0, box_width * box_height)
    side = math.sqrt(box_area / target_occupancy)
    side = max(side, max(box_width, box_height) * 1.25)
    shortest = min(image_width, image_height)
    side = float(np.clip(side, shortest * min_crop_fraction, shortest * max_crop_fraction))
    side = max(32.0, min(side, float(shortest)))
    jitter_x = (_uniform_from_token(token, 3) * 2.0 - 1.0) * side * jitter_fraction
    jitter_y = (_uniform_from_token(token, 11) * 2.0 - 1.0) * side * jitter_fraction
    center_x = box.xc * image_width + jitter_x
    center_y = box.yc * image_height + jitter_y
    side_int = int(round(side))
    x1 = min(max(0, int(round(center_x - side / 2))), max(0, image_width - side_int))
    y1 = min(max(0, int(round(center_y - side / 2))), max(0, image_height - side_int))
    return x1, y1, min(image_width, x1 + side_int), min(image_height, y1 + side_int)


def csb_zoom_crops(
    image: np.ndarray,
    boxes: list[YoloBox],
    counts: Counter[int],
    *,
    image_token: str,
    beta: float = 0.999,
    small_area_threshold: float = 0.004,
    minimum_area: float = 1e-6,
    size_weight: float = 0.60,
    temperature: float = 0.50,
    max_crops_per_image: int = 1,
    min_selection_probability: float = 0.10,
    max_selection_probability: float = 0.90,
    target_occupancy_min: float = 0.01,
    target_occupancy_max: float = 0.04,
    min_crop_fraction: float = 0.20,
    max_crop_fraction: float = 0.75,
    jitter_fraction: float = 0.08,
    min_visibility: float = 0.70,
) -> list[CsbZoomSample]:
    """Generate deterministic class/scale-balanced context zoom crops.

    Selection follows a softmax distribution using deterministic Gumbel-top-k.
    Crop area is derived from a log-uniform target object occupancy.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image phải là BGR HxWx3.")
    if max_crops_per_image < 0:
        raise ValueError("max_crops_per_image không được âm.")
    if max_crops_per_image == 0:
        return []
    if not 0 <= min_selection_probability <= max_selection_probability <= 1:
        raise ValueError("Khoảng selection probability không hợp lệ.")
    if not 0 < target_occupancy_min <= target_occupancy_max < 1:
        raise ValueError("Khoảng target occupancy không hợp lệ.")
    candidates: list[tuple[int, YoloBox, float, float, float]] = []
    for index, box in enumerate(boxes):
        priority, size, rarity = csb_zoom_priority(
            box,
            counts,
            beta=beta,
            small_area_threshold=small_area_threshold,
            minimum_area=minimum_area,
            size_weight=size_weight,
        )
        if priority > 0:
            candidates.append((index, box, priority, size, rarity))
    ordered = _weighted_candidate_order(candidates, token=image_token, temperature=temperature)
    height, width = image.shape[:2]
    samples: list[CsbZoomSample] = []
    for index, target, priority, size, rarity in ordered:
        selection_probability = min_selection_probability + (
            max_selection_probability - min_selection_probability
        ) * priority
        accepted = _uniform_from_token(f"{image_token}:{index}:accept")
        if accepted > selection_probability:
            continue
        uniform = _uniform_from_token(f"{image_token}:{index}:occupancy")
        log_min, log_max = math.log(target_occupancy_min), math.log(target_occupancy_max)
        target_occupancy = math.exp(log_min + uniform * (log_max - log_min))
        window = _occupancy_crop_window(
            target,
            width,
            height,
            target_occupancy=target_occupancy,
            min_crop_fraction=min_crop_fraction,
            max_crop_fraction=max_crop_fraction,
            jitter_fraction=jitter_fraction,
            token=f"{image_token}:{index}:window",
        )
        transformed = _boxes_in_crop(boxes, window, width, height, min_visibility)
        if not transformed:
            continue
        x1, y1, x2, y2 = window
        samples.append(
            CsbZoomSample(
                image=image[y1:y2, x1:x2].copy(),
                boxes=transformed,
                target_class=target.class_id,
                source_area=target.area,
                priority=priority,
                size_score=size,
                rarity_score=rarity,
                selection_probability=selection_probability,
                target_occupancy=target_occupancy,
            )
        )
        if len(samples) >= max_crops_per_image:
            break
    return samples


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

