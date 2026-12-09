"""Deterministic robustness stress tests and degradation reports for P-2.5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class StressVariant:
    """One corrupted image plus the geometry needed to update boxes."""

    name: str
    image: np.ndarray
    parameters: dict[str, float | int]
    transform_matrix: np.ndarray | None = None


DEFAULT_ROBUSTNESS_CONFIG: dict[str, Any] = {
    "dark_factor": 0.50,
    "bright_factor": 1.40,
    "gaussian_sigmas": [15.0, 25.0],
    "salt_pepper_amount": 0.01,
    "motion_blur_kernel": 9,
    "rotation_degrees": [15.0, 30.0],
}


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image phải là numpy.ndarray.")
    if image.dtype != np.uint8:
        raise ValueError("image phải có dtype uint8.")
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image phải có kích thước HxWx3 và không rỗng.")


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """Scale intensity without changing geometry or annotations."""
    _validate_image(image)
    if factor <= 0:
        raise ValueError("brightness factor phải lớn hơn 0.")
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Add zero-mean Gaussian sensor noise."""
    _validate_image(image)
    if sigma <= 0:
        raise ValueError("Gaussian sigma phải lớn hơn 0.")
    noise = rng.normal(0.0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(
    image: np.ndarray, amount: float, rng: np.random.Generator
) -> np.ndarray:
    """Replace an equal share of pixels with black and white impulses."""
    _validate_image(image)
    if not 0 < amount < 1:
        raise ValueError("salt_pepper amount phải nằm trong (0, 1).")
    result = image.copy()
    height, width = image.shape[:2]
    pixel_count = int(round(height * width * amount))
    flat_indices = rng.choice(height * width, size=pixel_count, replace=False)
    rows, columns = np.unravel_index(flat_indices, (height, width))
    midpoint = pixel_count // 2
    result[rows[:midpoint], columns[:midpoint]] = 0
    result[rows[midpoint:], columns[midpoint:]] = 255
    return result


def apply_motion_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply horizontal motion blur while preserving image dimensions."""
    _validate_image(image)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("motion blur kernel phải là số lẻ >= 3.")
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def rotate_image(
    image: np.ndarray, degrees: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate in place and return the 2x3 affine matrix for box updates."""
    _validate_image(image)
    height, width = image.shape[:2]
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return rotated, matrix


def transform_boxes_xyxy(
    boxes: Sequence[Sequence[float]],
    matrix: np.ndarray,
    image_width: int,
    image_height: int,
    minimum_size: float = 1.0,
) -> np.ndarray:
    """Transform four box corners and return clipped axis-aligned boxes."""
    values = np.asarray(boxes, dtype=np.float32)
    if values.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("boxes phải có dạng Nx4 theo thứ tự x1,y1,x2,y2.")
    if matrix.shape not in {(2, 3), (3, 3)}:
        raise ValueError("matrix phải có kích thước 2x3 hoặc 3x3.")

    corners = np.stack(
        [
            values[:, [0, 1]],
            values[:, [2, 1]],
            values[:, [2, 3]],
            values[:, [0, 3]],
        ],
        axis=1,
    ).reshape(-1, 1, 2)
    if matrix.shape == (2, 3):
        transformed = cv2.transform(corners, matrix)
    else:
        transformed = cv2.perspectiveTransform(corners, matrix)
    transformed = transformed.reshape(-1, 4, 2)

    x_coordinates = transformed[:, :, 0]
    y_coordinates = transformed[:, :, 1]
    result = np.column_stack(
        [
            x_coordinates.min(axis=1),
            y_coordinates.min(axis=1),
            x_coordinates.max(axis=1),
            y_coordinates.max(axis=1),
        ]
    )
    result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, image_width - 1)
    result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, image_height - 1)
    valid = (
        (result[:, 2] - result[:, 0] >= minimum_size)
        & (result[:, 3] - result[:, 1] >= minimum_size)
    )
    return result[valid].astype(np.float32)


def generate_stress_variants(
    image: np.ndarray,
    config: Mapping[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, StressVariant]:
    """Generate all controlled P-2.5 corruptions with deterministic noise."""
    _validate_image(image)
    cfg = dict(DEFAULT_ROBUSTNESS_CONFIG)
    if config:
        cfg.update(config)
    rng = np.random.default_rng(seed)

    variants: dict[str, StressVariant] = {}
    for name, factor in (
        ("dark_50", float(cfg["dark_factor"])),
        ("bright_40", float(cfg["bright_factor"])),
    ):
        variants[name] = StressVariant(
            name, adjust_brightness(image, factor), {"factor": factor}
        )

    for sigma_value in cfg["gaussian_sigmas"]:
        sigma = float(sigma_value)
        name = f"gaussian_sigma{int(sigma)}"
        variants[name] = StressVariant(
            name,
            add_gaussian_noise(image, sigma, rng),
            {"sigma": sigma},
        )

    amount = float(cfg["salt_pepper_amount"])
    variants["salt_pepper"] = StressVariant(
        "salt_pepper",
        add_salt_pepper_noise(image, amount, rng),
        {"amount": amount},
    )

    kernel_size = int(cfg["motion_blur_kernel"])
    variants[f"motion_blur_k{kernel_size}"] = StressVariant(
        f"motion_blur_k{kernel_size}",
        apply_motion_blur(image, kernel_size),
        {"kernel_size": kernel_size},
    )

    for degree_value in cfg["rotation_degrees"]:
        degrees = float(degree_value)
        rotated, matrix = rotate_image(image, degrees)
        name = f"rotate_{int(degrees)}"
        variants[name] = StressVariant(
            name,
            rotated,
            {"degrees": degrees},
            transform_matrix=matrix,
        )
    return variants


def compute_metric_degradation(
    baseline_metrics: Mapping[str, float],
    condition_metrics: Mapping[str, Mapping[str, float]],
    metric_names: Sequence[str] = ("precision", "recall", "map50", "map50_95"),
) -> list[dict[str, float | str]]:
    """Compute absolute and relative drops without inventing missing values."""
    rows: list[dict[str, float | str]] = []
    for condition, metrics in condition_metrics.items():
        row: dict[str, float | str] = {"condition": condition}
        for metric in metric_names:
            if metric not in baseline_metrics or metric not in metrics:
                continue
            baseline = float(baseline_metrics[metric])
            value = float(metrics[metric])
            absolute_drop = baseline - value
            row[metric] = value
            row[f"{metric}_drop"] = absolute_drop
            row[f"{metric}_drop_percent"] = (
                absolute_drop / baseline * 100.0 if baseline != 0 else 0.0
            )
        rows.append(row)
    return rows
