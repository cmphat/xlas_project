"""Adaptive illumination enhancement for P-1.4 ablation experiments.

Images use OpenCV's BGR channel order. The module is deliberately separate from
Minh's general preprocessing pipeline so baseline ownership stays unambiguous.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class EnhancementDecision:
    """Recorded decision for reproducible adaptive preprocessing."""

    luminance_mean: float
    luminance_std: float
    lighting: str
    gamma: float
    clahe_clip_limit: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class SmoothLuminanceDecision:
    """Continuous, color-preserving enhancement decision for traffic scenes."""

    percentile_10: float
    median: float
    percentile_90: float
    dynamic_range: float
    gamma: float
    clahe_clip_limit: float
    blend_strength: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


DEFAULT_CONFIG: dict[str, Any] = {
    "dark_threshold": 0.35,
    "bright_threshold": 0.75,
    "low_contrast_threshold": 0.18,
    "dark_gamma": 0.65,
    "bright_gamma": 1.35,
    "fixed_clahe_clip_limit": 2.0,
    "adaptive_clahe_clip_min": 1.5,
    "adaptive_clahe_clip_max": 3.5,
    "tile_grid_size": [8, 8],
    "smooth_target_median": 0.52,
    "smooth_dark_boundary": 0.38,
    "smooth_bright_boundary": 0.68,
    "smooth_gamma_min": 0.65,
    "smooth_gamma_max": 1.45,
    "smooth_contrast_floor": 0.32,
    "smooth_clahe_clip_min": 1.2,
    "smooth_clahe_clip_max": 2.6,
    "smooth_max_blend": 0.70,
}


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image phải là numpy.ndarray.")
    if image.dtype != np.uint8:
        raise ValueError("image phải có dtype uint8 trong khoảng [0, 255].")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image phải có kích thước HxWx3 (BGR).")
    if image.size == 0:
        raise ValueError("image không được rỗng.")


def _merged_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if config:
        merged.update(config)

    dark = float(merged["dark_threshold"])
    bright = float(merged["bright_threshold"])
    if not 0.0 < dark < bright < 1.0:
        raise ValueError("Cần 0 < dark_threshold < bright_threshold < 1.")

    gamma_values = (float(merged["dark_gamma"]), float(merged["bright_gamma"]))
    if any(value <= 0 for value in gamma_values):
        raise ValueError("Các giá trị gamma phải lớn hơn 0.")

    clip_min = float(merged["adaptive_clahe_clip_min"])
    clip_max = float(merged["adaptive_clahe_clip_max"])
    if not 0 < clip_min <= clip_max:
        raise ValueError("CLAHE clip min/max không hợp lệ.")

    grid = merged["tile_grid_size"]
    if len(grid) != 2 or any(int(value) <= 0 for value in grid):
        raise ValueError("tile_grid_size phải gồm hai số nguyên dương.")
    smooth_dark = float(merged["smooth_dark_boundary"])
    smooth_bright = float(merged["smooth_bright_boundary"])
    if not 0 < smooth_dark < smooth_bright < 1:
        raise ValueError("Biên sáng smooth phải thỏa 0 < dark < bright < 1.")
    if not 0 < float(merged["smooth_gamma_min"]) <= 1 <= float(merged["smooth_gamma_max"]):
        raise ValueError("Khoảng gamma smooth phải chứa 1.")
    if not 0 <= float(merged["smooth_max_blend"]) <= 1:
        raise ValueError("smooth_max_blend phải thuộc [0, 1].")
    return merged


def measure_luminance(image: np.ndarray) -> tuple[float, float]:
    """Return mean and standard deviation of LAB luminance in [0, 1]."""
    _validate_image(image)
    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    return float(luminance.mean() / 255.0), float(luminance.std() / 255.0)


def select_enhancement(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> EnhancementDecision:
    """Select gamma and CLAHE strength from measured illumination statistics."""
    cfg = _merged_config(config)
    mean, std = measure_luminance(image)

    if mean < float(cfg["dark_threshold"]):
        lighting = "dark"
        gamma = float(cfg["dark_gamma"])
    elif mean > float(cfg["bright_threshold"]):
        lighting = "bright"
        gamma = float(cfg["bright_gamma"])
    else:
        lighting = "normal"
        gamma = 1.0

    contrast_threshold = float(cfg["low_contrast_threshold"])
    clip_min = float(cfg["adaptive_clahe_clip_min"])
    clip_max = float(cfg["adaptive_clahe_clip_max"])
    contrast_deficit = max(
        0.0, min(1.0, (contrast_threshold - std) / contrast_threshold)
    )
    clip_limit = clip_min + contrast_deficit * (clip_max - clip_min)

    return EnhancementDecision(
        luminance_mean=mean,
        luminance_std=std,
        lighting=lighting,
        gamma=gamma,
        clahe_clip_limit=clip_limit,
    )


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Apply deterministic gamma correction with an 8-bit lookup table."""
    _validate_image(image)
    if gamma <= 0:
        raise ValueError("gamma phải lớn hơn 0.")
    table = np.round(((np.arange(256) / 255.0) ** gamma) * 255.0).astype(np.uint8)
    return cv2.LUT(image, table)


def apply_clahe_luminance(
    image: np.ndarray,
    clip_limit: float,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE only to LAB luminance to limit color distortion."""
    _validate_image(image)
    if clip_limit <= 0:
        raise ValueError("clip_limit phải lớn hơn 0.")
    if len(tile_grid_size) != 2 or any(value <= 0 for value in tile_grid_size):
        raise ValueError("tile_grid_size phải gồm hai số nguyên dương.")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=tuple(map(int, tile_grid_size))
    )
    enhanced = cv2.merge((clahe.apply(luminance), channel_a, channel_b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def adaptive_gamma_clahe(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> tuple[np.ndarray, EnhancementDecision]:
    """Run adaptive gamma followed by contrast-aware CLAHE."""
    cfg = _merged_config(config)
    decision = select_enhancement(image, cfg)
    gamma_corrected = apply_gamma(image, decision.gamma)
    grid = tuple(map(int, cfg["tile_grid_size"]))
    enhanced = apply_clahe_luminance(
        gamma_corrected, decision.clahe_clip_limit, grid
    )
    return enhanced, decision


def smooth_adaptive_luminance(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> tuple[np.ndarray, SmoothLuminanceDecision]:
    """Enhance LAB luminance continuously while preserving traffic-sign colors.

    Robust percentiles replace hard decisions. Well-exposed, high-contrast scenes
    remain unchanged; difficult scenes receive conservative gamma/CLAHE blended
    only into luminance. Parameters are deterministic and never fitted on test.
    """
    cfg = _merged_config(config)
    _validate_image(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    normalized = luminance.astype(np.float32) / 255.0
    p10, median, p90 = (float(value) for value in np.percentile(normalized, (10, 50, 90)))
    dynamic_range = p90 - p10

    dark_boundary = float(cfg["smooth_dark_boundary"])
    bright_boundary = float(cfg["smooth_bright_boundary"])
    target = float(cfg["smooth_target_median"])
    if median < dark_boundary:
        exposure_need = (dark_boundary - median) / max(dark_boundary, 1e-6)
        raw_gamma = np.log(target) / np.log(max(median, 1.0 / 255.0))
    elif median > bright_boundary:
        exposure_need = (median - bright_boundary) / max(1.0 - bright_boundary, 1e-6)
        raw_gamma = np.log(target) / np.log(min(median, 1.0 - 1.0 / 255.0))
    else:
        exposure_need = 0.0
        raw_gamma = 1.0
    gamma = float(
        np.clip(raw_gamma, float(cfg["smooth_gamma_min"]), float(cfg["smooth_gamma_max"]))
    )

    contrast_floor = float(cfg["smooth_contrast_floor"])
    contrast_need = float(np.clip((contrast_floor - dynamic_range) / contrast_floor, 0.0, 1.0))
    need = max(exposure_need, contrast_need)
    blend = float(np.clip(need * float(cfg["smooth_max_blend"]), 0.0, 1.0))
    clip_min = float(cfg["smooth_clahe_clip_min"])
    clip_max = float(cfg["smooth_clahe_clip_max"])
    clip_limit = clip_min + contrast_need * (clip_max - clip_min)

    if blend <= 1e-6:
        enhanced = image.copy()
    else:
        gamma_l = np.round((normalized**gamma) * 255.0).astype(np.uint8)
        if contrast_need > 1e-6:
            clahe = cv2.createCLAHE(
                clipLimit=clip_limit,
                tileGridSize=tuple(map(int, cfg["tile_grid_size"])),
            )
            gamma_l = clahe.apply(gamma_l)
        blended_l = cv2.addWeighted(luminance, 1.0 - blend, gamma_l, blend, 0.0)
        enhanced_lab = cv2.merge((blended_l, channel_a, channel_b))
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    decision = SmoothLuminanceDecision(
        percentile_10=p10,
        median=median,
        percentile_90=p90,
        dynamic_range=dynamic_range,
        gamma=gamma,
        clahe_clip_limit=clip_limit,
        blend_strength=blend,
    )
    return enhanced, decision


def create_ablation_variants(
    image: np.ndarray, config: dict[str, Any] | None = None
) -> tuple[dict[str, np.ndarray], EnhancementDecision]:
    """Create controlled preprocessing variants for the P-1.4 experiment."""
    cfg = _merged_config(config)
    decision = select_enhancement(image, cfg)
    grid = tuple(map(int, cfg["tile_grid_size"]))
    gamma_image = apply_gamma(image, decision.gamma)

    smooth_image, _ = smooth_adaptive_luminance(image, cfg)
    variants = {
        "baseline": image.copy(),
        "fixed_clahe": apply_clahe_luminance(
            image, float(cfg["fixed_clahe_clip_limit"]), grid
        ),
        "adaptive_gamma": gamma_image,
        "adaptive_gamma_clahe": apply_clahe_luminance(
            gamma_image, decision.clahe_clip_limit, grid
        ),
        "smooth_luminance": smooth_image,
    }
    return variants, decision

