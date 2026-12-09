"""High-precision image conditioning & retroreflective surface analysis pipeline.

Designed for security/traffic surveillance cameras where color fidelity, edge
sharpness, geometric integrity, and material/surface discrimination (separating
retroreflective metallic signs from cloth, foliage, and urban clutter) are critical.

Public image convention: RGB (`uint8` in [0, 255] or float in [0.0, 1.0]).
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def _as_uint8(image: Any) -> tuple[np.ndarray, bool]:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    was_unit_float = (
        np.issubdtype(array.dtype, np.floating)
        and float(array.max()) <= 1.0 + 1e-6
        and float(array.min()) >= -1e-6
    )
    if was_unit_float:
        array = array * 255.0
    return np.clip(array, 0.0, 255.0).astype(np.uint8), was_unit_float


def _restore_range(image: np.ndarray, was_unit_float: bool) -> np.ndarray:
    return image.astype(np.float32) / 255.0 if was_unit_float else image


def correct_color_cast(
    image: Any,
    minkowski_norm: float = 6.0,
    saturation_protect: float = 0.96,
) -> Any:
    """Shades-of-Gray illuminant color constancy with highlight protection.

    Removes yellow sodium-vapor streetlamp cast, blue/green rainy overcast tint,
    and dusk color shifts while preserving saturated traffic-sign pigments.
    """
    if minkowski_norm <= 0:
        raise ValueError("minkowski_norm must be positive")
    image_u8, was_unit_float = _as_uint8(image)
    if image_u8.ndim != 3 or image_u8.shape[-1] != 3:
        return _restore_range(image_u8, was_unit_float)

    rgb = image_u8.astype(np.float32) / 255.0
    max_ch = rgb.max(axis=-1)
    min_ch = rgb.min(axis=-1)
    valid_mask = (max_ch < saturation_protect) & (min_ch > 0.02)
    sample = rgb[valid_mask] if int(valid_mask.sum()) >= 64 else rgb.reshape(-1, 3)

    p = float(minkowski_norm)
    illuminant = np.power(np.mean(np.power(np.clip(sample, 1e-4, 1.0), p), axis=0), 1.0 / p)
    target_gray = float(np.mean(illuminant))
    gains = np.clip(target_gray / np.maximum(illuminant, 1e-4), 0.72, 1.38)

    balanced = np.clip(rgb * gains.reshape(1, 1, 3) * 255.0, 0.0, 255.0).astype(np.uint8)
    return _restore_range(balanced, was_unit_float)


def resize_letterbox(
    image: Any,
    size: tuple[int, int] = (64, 64),
) -> Any:
    """Aspect-ratio-preserving resize with reflection border padding.

    Prevents circular signs from squashing into ellipses or equilateral warning
    triangles from warping angles. Uses INTER_CUBIC when upscaling tiny distant
    crops and INTER_AREA when downsampling high-res crops.
    """
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError("size must be a positive (width, height) tuple")
    image_u8, was_unit_float = _as_uint8(image)
    if image_u8.ndim not in (2, 3):
        raise ValueError("image must have shape (H, W) or (H, W, C)")

    target_w, target_h = int(size[0]), int(size[1])
    src_h, src_w = image_u8.shape[:2]
    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(image_u8, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    if pad_w > 0 or pad_h > 0:
        resized = cv2.copyMakeBorder(resized, top, bottom, left, right, borderType=cv2.BORDER_REFLECT_101)
    return _restore_range(resized, was_unit_float)


def resize_image(
    image: Any,
    size: tuple[int, int] = (64, 64),
    preserve_aspect: bool = False,
) -> Any:
    """Resize an image to `(width, height)` with adaptive interpolation."""
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError("size must be a positive (width, height) tuple")
    if preserve_aspect:
        return resize_letterbox(image, size=size)
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    if array.ndim not in (2, 3):
        raise ValueError("image must have shape (H, W) or (H, W, C)")
    src_h, src_w = array.shape[:2]
    interp = cv2.INTER_CUBIC if (size[0] > src_w or size[1] > src_h) else cv2.INTER_AREA
    return cv2.resize(array, (int(size[0]), int(size[1])), interpolation=interp)


def normalize_image(
    image: Any,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> Any:
    """Scale pixels to `[0, 1]`, optionally followed by per-channel standardization."""
    array = np.asarray(image).astype(np.float32)
    if array.size == 0:
        raise ValueError("image must not be empty")
    if float(array.max()) > 1.0 or float(array.min()) < 0.0:
        array = array / 255.0
    array = np.clip(array, 0.0, 1.0)
    if mean is None and std is None:
        return array
    if mean is None or std is None:
        raise ValueError("mean and std must be provided together")
    if array.ndim != 3 or array.shape[-1] != len(mean):
        raise ValueError("mean/std length must match the image channel count")
    mean_array = np.asarray(mean, dtype=np.float32).reshape(1, 1, -1)
    std_array = np.asarray(std, dtype=np.float32).reshape(1, 1, -1)
    if np.any(std_array <= 0):
        raise ValueError("std values must be positive")
    return (array - mean_array) / std_array


def apply_clahe(
    image: Any,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> Any:
    """Apply CLAHE solely on the perceptual lightness channel `L*` in CIE-LAB.

    Boosts shadow/backlit traffic-sign legibility without corrupting `a*`/`b*`
    chromaticity angles.
    """
    if clip_limit <= 0 or len(tile_grid_size) != 2 or min(tile_grid_size) <= 0:
        raise ValueError("clip_limit and tile_grid_size must be positive")
    image_u8, was_unit_float = _as_uint8(image)
    h, w = image_u8.shape[:2]
    gx = max(2, min(int(tile_grid_size[0]), max(2, w // 8)))
    gy = max(2, min(int(tile_grid_size[1]), max(2, h // 8)))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(gx, gy))
    if image_u8.ndim == 2:
        enhanced = clahe.apply(image_u8)
    elif image_u8.ndim == 3 and image_u8.shape[-1] == 3:
        lab = cv2.cvtColor(image_u8, cv2.COLOR_RGB2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    else:
        raise ValueError("image must be grayscale or RGB")
    return _restore_range(enhanced, was_unit_float)


def denoise_image(
    image: Any,
    method: str = "bilateral",
    kernel_size: int = 5,
    sigma_color: float = 45.0,
    sigma_space: float = 45.0,
) -> Any:
    """Apply edge-aware bilateral, median, or Gaussian denoising."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    image_u8, was_unit_float = _as_uint8(image)
    method_norm = method.lower().strip()
    if method_norm == "gaussian":
        denoised = cv2.GaussianBlur(image_u8, (kernel_size, kernel_size), 0)
    elif method_norm == "median":
        denoised = cv2.medianBlur(image_u8, kernel_size)
    elif method_norm == "bilateral":
        d = max(5, int(kernel_size))
        denoised = cv2.bilateralFilter(image_u8, d, float(sigma_color), float(sigma_space))
    else:
        raise ValueError("method must be one of: gaussian, median, bilateral")
    return _restore_range(denoised, was_unit_float)


def sharpen_detail(
    image: Any,
    amount: float = 0.35,
    threshold: int = 4,
) -> Any:
    """Noise-gated Unsharp Masking to crisp up speed-limit digits and pictograms."""
    if amount <= 0:
        return image
    image_u8, was_unit_float = _as_uint8(image)
    blurred = cv2.GaussianBlur(image_u8, (0, 0), sigmaX=1.1)
    diff = image_u8.astype(np.int16) - blurred.astype(np.int16)
    mask = np.abs(diff) >= int(threshold)
    sharpened = image_u8.astype(np.float32) + np.where(mask, diff * float(amount), 0.0)
    sharpened_u8 = np.clip(sharpened, 0.0, 255.0).astype(np.uint8)
    return _restore_range(sharpened_u8, was_unit_float)


def compute_surface_material_map(image: Any) -> dict[str, np.ndarray]:
    """Discriminate retroreflective metallic traffic-sign surfaces from urban clutter.

    Combines three physical/optical cues:
    1. `chromatic_purity`: Perceptual QCVN pigment response in CIE-LAB + HSV
       (separating high-purity retroreflective red/blue/yellow sign sheeting
       from muted brick, skin, wet asphalt, and pastel clothing).
    2. `rim_contrast`: Scharr step-edge energy capturing crisp high-contrast
       sign borders and interior symbols.
    3. `surface_flatness`: Inverse high-frequency micro-roughness (penalizing
       chaotic foliage/gravel textures while rewarding smooth metallic plates).

    Returns dictionary with `material_score` in [0, 1], `chromatic_purity`,
    `rim_contrast`, `surface_flatness`, and per-color QCVN masks (`red`, `blue`, `yellow`).
    """
    image_u8, _ = _as_uint8(image)
    if image_u8.ndim != 3 or image_u8.shape[-1] != 3:
        raise ValueError("compute_surface_material_map expects an RGB image")

    balanced = correct_color_cast(image_u8)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(balanced, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(balanced, cv2.COLOR_RGB2GRAY).astype(np.float32)

    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    a_centered = lab[..., 1] - 128.0  # +a is red/magenta, -a is green
    b_centered = lab[..., 2] - 128.0  # +b is yellow, -b is blue

    # QCVN retroreflective color masks (strictly excluding pink/magenta clothing H in 140..168)
    red_hsv = ((h_ch <= 11) | (h_ch >= 170)) & (s_ch >= 75) & (v_ch >= 45)
    red_lab = (a_centered >= 20.0) & (b_centered >= -10.0)
    red_mask = (red_hsv & red_lab).astype(np.uint8) * 255

    blue_hsv = (h_ch >= 95) & (h_ch <= 130) & (s_ch >= 75) & (v_ch >= 42)
    blue_lab = (b_centered <= -16.0)
    blue_mask = (blue_hsv & blue_lab).astype(np.uint8) * 255

    yellow_hsv = (h_ch >= 16) & (h_ch <= 36) & (s_ch >= 85) & (v_ch >= 70)
    yellow_lab = (b_centered >= 22.0) & (a_centered >= -10.0)
    yellow_mask = (yellow_hsv & yellow_lab).astype(np.uint8) * 255

    chroma_mag = np.sqrt(a_centered ** 2 + b_centered ** 2)
    chromatic_purity = np.clip((chroma_mag / 60.0) * (s_ch / 255.0) * np.clip(v_ch / 190.0, 0.25, 1.0), 0.0, 1.0)

    # Step-edge energy via Scharr operator
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    p98 = float(np.percentile(grad_mag, 98))
    rim_contrast = np.clip(grad_mag / max(p98, 1.0), 0.0, 1.0)
    rim_halo = cv2.GaussianBlur(rim_contrast, (5, 5), 1.2)

    # Surface flatness: metallic sheeting has smooth patches vs noisy tree leaves
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    micro_roughness = cv2.blur(lap, (7, 7)) / (cv2.blur(grad_mag, (7, 7)) * 0.10 + 18.0)
    surface_flatness = np.clip(1.0 - 0.65 * micro_roughness, 0.05, 1.0)

    # Fill enclosed sign interiors (e.g. white core inside red prohibition ring)
    qcvn_union = cv2.bitwise_or(cv2.bitwise_or(red_mask, blue_mask), yellow_mask)
    closed_union = cv2.morphologyEx(qcvn_union, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    plate_fill = np.zeros_like(closed_union)
    cnts, _ = cv2.findContours(closed_union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        if cv2.contourArea(cnt) >= 36:
            cv2.drawContours(plate_fill, [cnt], -1, 255, thickness=-1)

    qcvn_region = cv2.GaussianBlur((plate_fill > 0).astype(np.float32), (5, 5), 1.0)
    base_response = 0.50 * np.maximum(chromatic_purity, (plate_fill > 0).astype(np.float32) * 0.65) + 0.30 * rim_halo + 0.20 * surface_flatness
    material_score = np.clip(base_response * (0.08 + 0.92 * qcvn_region), 0.0, 1.0).astype(np.float32)

    return {
        "balanced_rgb": balanced,
        "material_score": material_score,
        "chromatic_purity": chromatic_purity.astype(np.float32),
        "rim_contrast": rim_contrast.astype(np.float32),
        "surface_flatness": surface_flatness.astype(np.float32),
        "red_mask": red_mask,
        "blue_mask": blue_mask,
        "yellow_mask": yellow_mask,
    }


def measure_image_quality(image: Any) -> dict[str, float]:
    """Compute quantitative surveillance camera image-quality telemetry."""
    image_u8, _ = _as_uint8(image)
    gray = cv2.cvtColor(image_u8, cv2.COLOR_RGB2GRAY) if image_u8.ndim == 3 else image_u8
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_rms = float(gray.std())
    brightness_mean = float(gray.mean())

    color_cast_idx = 0.0
    saturation_mean = 0.0
    if image_u8.ndim == 3 and image_u8.shape[-1] == 3:
        lab = cv2.cvtColor(image_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        da = float(lab[..., 1].mean() - 128.0)
        db = float(lab[..., 2].mean() - 128.0)
        color_cast_idx = float(np.hypot(da, db))
        hsv = cv2.cvtColor(image_u8, cv2.COLOR_RGB2HSV)
        saturation_mean = float(hsv[..., 1].mean())

    return {
        "width": int(image_u8.shape[1]),
        "height": int(image_u8.shape[0]),
        "sharpness_laplacian": round(sharpness, 2),
        "contrast_rms": round(contrast_rms, 2),
        "brightness_mean": round(brightness_mean, 2),
        "color_cast_index": round(color_cast_idx, 2),
        "saturation_mean": round(saturation_mean, 2),
    }


def augment_image(
    image: Any,
    rotation_deg: float = 10.0,
    brightness_delta: float = 0.15,
    allow_horizontal_flip: bool = False,
) -> Any:
    """Apply label-preserving geometric/photometric augmentation.

    CRITICAL SAFETY RULE: `allow_horizontal_flip` defaults to `False` and must
    never be enabled globally because flipping directional traffic signs (e.g.
    No Left Turn vs No Right Turn) corrupts ground-truth semantics.
    """
    if rotation_deg < 0 or brightness_delta < 0:
        raise ValueError("rotation_deg and brightness_delta must be non-negative")
    image_u8, was_unit_float = _as_uint8(image)
    height, width = image_u8.shape[:2]
    angle = float(np.random.uniform(-rotation_deg, rotation_deg))
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    augmented = cv2.warpAffine(
        image_u8,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if brightness_delta:
        factor = float(np.random.uniform(1.0 - brightness_delta, 1.0 + brightness_delta))
        augmented = np.clip(augmented.astype(np.float32) * factor, 0.0, 255.0).astype(np.uint8)
    if allow_horizontal_flip:
        augmented = cv2.flip(augmented, 1)
    return _restore_range(augmented, was_unit_float)


def inspect_preprocessing_stages(
    image: Any,
    use_color_constancy: bool = True,
    use_clahe: bool = True,
    use_denoise: bool = True,
    denoise_method: str = "bilateral",
    use_sharpen: bool = True,
) -> dict[str, Any]:
    """Execute full forensic image-conditioning chain and return every stage + metrics."""
    t0 = time.perf_counter()
    raw_u8, _ = _as_uint8(image)
    stage_images: dict[str, np.ndarray] = {"raw": raw_u8}

    curr = raw_u8
    if use_color_constancy:
        curr = correct_color_cast(curr)
    stage_images["color_calibrated"] = curr

    if use_denoise:
        curr = denoise_image(curr, method=denoise_method, kernel_size=5)
    stage_images["denoised"] = curr

    if use_clahe:
        curr = apply_clahe(curr, clip_limit=2.2, tile_grid_size=(8, 8))
    stage_images["clahe_lab"] = curr

    if use_sharpen:
        curr = sharpen_detail(curr, amount=0.35, threshold=4)
    stage_images["conditioned"] = curr

    surface = compute_surface_material_map(curr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "stages": stage_images,
        "surface": surface,
        "quality_before": measure_image_quality(raw_u8),
        "quality_after": measure_image_quality(curr),
        "latency_ms": round(elapsed_ms, 2),
    }


def run_preprocessing_pipeline(image: Any, config: dict[str, Any] | None = None) -> Any:
    """Run configured resize, color constancy, denoise, CLAHE, sharpen, augment, and normalization."""
    settings = config or {}
    preprocessing = settings.get("preprocessing", settings)
    image_settings = settings.get("image", {})
    width = int(image_settings.get("width", 64))
    height = int(image_settings.get("height", 64))
    preserve_aspect = bool(image_settings.get("preserve_aspect_ratio", False))

    output = resize_image(image, (width, height), preserve_aspect=preserve_aspect)

    cc = preprocessing.get("color_constancy", {})
    if cc.get("enabled", False):
        output = correct_color_cast(
            output,
            minkowski_norm=float(cc.get("minkowski_norm", 6.0)),
            saturation_protect=float(cc.get("saturation_protect", 0.96)),
        )

    denoise = preprocessing.get("denoise", {})
    if denoise.get("enabled", False):
        output = denoise_image(
            output,
            method=str(denoise.get("method", "bilateral")),
            kernel_size=int(denoise.get("kernel_size", 5)),
            sigma_color=float(denoise.get("sigma_color", 45.0)),
            sigma_space=float(denoise.get("sigma_space", 45.0)),
        )

    clahe = preprocessing.get("clahe", {})
    if clahe.get("enabled", False):
        output = apply_clahe(
            output,
            clip_limit=float(clahe.get("clip_limit", 2.0)),
            tile_grid_size=tuple(clahe.get("tile_grid_size", (8, 8))),
        )

    sharpen = preprocessing.get("sharpen", {})
    if sharpen.get("enabled", False):
        output = sharpen_detail(
            output,
            amount=float(sharpen.get("amount", 0.35)),
            threshold=int(sharpen.get("threshold", 4)),
        )

    augment = preprocessing.get("augment", {})
    if augment.get("enabled", False):
        output = augment_image(
            output,
            rotation_deg=float(augment.get("rotation_deg", 10.0)),
            brightness_delta=float(augment.get("brightness_delta", 0.15)),
            allow_horizontal_flip=bool(augment.get("horizontal_flip", False)),
        )

    normalize = preprocessing.get("normalize", {})
    if normalize.get("enabled", True):
        method = str(normalize.get("method", "rescale_0_1")).lower()
        if method in {"standardize", "zscore", "mean_std"}:
            output = normalize_image(
                output,
                mean=tuple(normalize.get("mean", (0.485, 0.456, 0.406))),
                std=tuple(normalize.get("std", (0.229, 0.224, 0.225))),
            )
        else:
            output = normalize_image(output)
    return output
