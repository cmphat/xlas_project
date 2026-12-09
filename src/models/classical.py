"""High-speed traffic-sign proposal & multi-descriptor SVM recognition engine.

Architecture:
1. Proposal Stage (`detect_candidates`):
   - Color-constancy + QCVN retroreflective chromaticity masks (Red, Blue, Yellow)
   - Hole-filled rim reconstruction so thin red rings on distant signs (14x14+ px)
     are preserved as complete discs/triangles instead of being eroded away
   - Surface Material Score + Geometric Shape Verification (Circularity, Solidity,
     Polygon Vertex Topology) + Non-Maximum Suppression (NMS)
2. Recognition Stage (`ClassicalTrafficSignClassifier`):
   - Color-calibrated, CLAHE-enhanced, aspect-preserving 64x64 conditioning
   - SIMD C++ `cv2.HOGDescriptor` at two scales:
       * Global structural HOG (64x64) for sign shape & border geometry
       * Fine central pictogram HOG (40x40 -> 32x32, 4x4 cells) for digits (40/50/60/80) & arrows
   - Concentric Spatial Color & Chromaticity Histograms (Inner Core vs Rim Annulus,
     suppressing background asphalt/foliage in the 4 crop corners) in HSV + CIE-LAB
   - Calibrated RBF Support Vector Machine with Top-K probability ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import cv2

from src.preprocessing.pipeline import (
    apply_clahe,
    compute_surface_material_map,
    correct_color_cast,
    resize_letterbox,
    sharpen_detail,
)


def _classical_config(config: dict[str, Any] | None) -> dict[str, Any]:
    config = config or {}
    return config.get("training", {}).get("classical", config.get("classical", config))


def _to_rgb_uint8(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("image must have shape (H, W, 3)")
    if np.issubdtype(array.dtype, np.floating) and float(array.max()) <= 1.0 + 1e-6:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


# Pre-allocated concentric spatial masks for 64x64 crops (excludes noisy corners)
_GRID_Y, _GRID_X = np.ogrid[:64, :64]
_NORM_RADIUS = np.sqrt(((_GRID_X - 31.5) / 31.5) ** 2 + ((_GRID_Y - 31.5) / 31.5) ** 2)
_CORE_MASK = (_NORM_RADIUS <= 0.56).astype(np.uint8) * 255
_RIM_MASK = ((_NORM_RADIUS > 0.52) & (_NORM_RADIUS <= 0.96)).astype(np.uint8) * 255


def _fast_hog_descriptor(
    gray: np.ndarray,
    cell_size: tuple[int, int] = (8, 8),
    block_cells: tuple[int, int] = (2, 2),
    orientations: int = 9,
) -> np.ndarray:
    """Vectorized Dalal-Triggs HOG with bilinear orientation voting and L2-Hys normalization."""
    h, w = gray.shape[:2]
    cy, cx = int(cell_size[1]), int(cell_size[0])
    by, bx = int(block_cells[1]), int(block_cells[0])

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    bin_f = ang * (orientations / 180.0)
    fl = np.floor(bin_f)
    b0 = fl.astype(np.int32) % orientations
    b1 = (b0 + 1) % orientations
    w1 = bin_f - fl
    bins = np.arange(orientations, dtype=np.int32)

    votes = (
        (b0[..., None] == bins) * (mag * (1.0 - w1))[..., None]
        + (b1[..., None] == bins) * (mag * w1)[..., None]
    )
    ny, nx = h // cy, w // cx
    cell_hist = votes[: ny * cy, : nx * cx].reshape(ny, cy, nx, cx, orientations).sum(axis=(1, 3))
    blocks = np.lib.stride_tricks.sliding_window_view(cell_hist, (by, bx), axis=(0, 1))
    flat = blocks.reshape(-1, by * bx * orientations)
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-5)
    flat = np.minimum(flat, 0.2)
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-5)
    return flat.ravel().astype(np.float32)


def _condition_crop_64(image: Any, use_color_calibration: bool = True) -> np.ndarray:
    """Condition an isolated sign crop without Gray-World hue neutralization."""
    rgb = _to_rgb_uint8(image)
    crop64 = resize_letterbox(rgb, (64, 64))
    if use_color_calibration:
        # Never run Gray-World on an isolated single-sign crop (it cancels dominant red/blue sign hue).
        # Apply lightness-only CLAHE in CIE-LAB + edge sharpening so chromaticity stays 100% faithful.
        crop64 = apply_clahe(crop64, clip_limit=2.0, tile_grid_size=(4, 4))
        crop64 = sharpen_detail(crop64, amount=0.30, threshold=3)
    return crop64


def _spatial_color_features(crop64: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    hsv = cv2.cvtColor(crop64, cv2.COLOR_RGB2HSV)
    parts: list[np.ndarray] = []

    use_rings = bool(config.get("use_spatial_rings", True))
    zones = [_CORE_MASK, _RIM_MASK] if use_rings else [None]

    h_bins, s_bins, v_bins = (int(x) for x in config.get("hsv_bins", (12, 8, 8)))
    for mask in zones:
        hs_hist = cv2.calcHist([hsv], [0, 1], mask, [h_bins, s_bins], [0, 180, 0, 256])
        hs_hist = cv2.normalize(hs_hist, hs_hist).flatten()
        v_hist = cv2.calcHist([hsv], [2], mask, [v_bins], [0, 256])
        v_hist = cv2.normalize(v_hist, v_hist).flatten()
        parts.extend([hs_hist, v_hist])

    if bool(config.get("use_lab_chroma", True)):
        lab = cv2.cvtColor(crop64, cv2.COLOR_RGB2LAB)
        for mask in zones:
            ab_hist = cv2.calcHist([lab], [1, 2], mask, [8, 8], [0, 256, 0, 256])
            ab_hist = cv2.normalize(ab_hist, ab_hist).flatten()
            parts.append(ab_hist)

    return np.concatenate(parts).astype(np.float32)


def _feature_for_image(image: Any, config: dict[str, Any]) -> np.ndarray:
    use_cc = bool(config.get("condition_crop", True))
    crop64 = _condition_crop_64(image, use_color_calibration=use_cc)
    gray = cv2.cvtColor(crop64, cv2.COLOR_RGB2GRAY)

    orientations = int(config.get("hog_orientations", 9))
    ppc = tuple(int(x) for x in config.get("hog_pixels_per_cell", (8, 8)))
    cpb = tuple(int(x) for x in config.get("hog_cells_per_block", (2, 2)))

    feat_parts = [_fast_hog_descriptor(gray, cell_size=ppc, block_cells=cpb, orientations=orientations)]
    if bool(config.get("use_fine_center_hog", True)):
        center = gray[10:54, 10:54]
        center32 = cv2.resize(center, (32, 32), interpolation=cv2.INTER_AREA)
        feat_parts.append(_fast_hog_descriptor(center32, cell_size=(4, 4), block_cells=(2, 2), orientations=orientations))

    hog_vec = np.concatenate(feat_parts)
    hog_vec = hog_vec / (np.linalg.norm(hog_vec) + 1e-6)

    color_vec = _spatial_color_features(crop64, config)
    color_vec = (color_vec / (np.linalg.norm(color_vec) + 1e-6)) * 0.85

    parts = [hog_vec, color_vec]
    if bool(config.get("use_dodg_clbp", False)):
        from src.preprocessing.dodg_clbp import extract_dodg_clbp_features

        dodg_vec = extract_dodg_clbp_features(gray) * 0.65
        parts.append(dodg_vec)

    return np.concatenate(parts).astype(np.float32)


def extract_features(images: Sequence[Any], config: dict[str, Any] | None = None) -> np.ndarray:
    """Extract multi-scale HOG + concentric HSV/CIE-LAB features."""
    settings = _classical_config(config)
    if not images:
        return np.empty((0, 0), dtype=np.float32)
    features = [_feature_for_image(img, settings) for img in images]
    return np.vstack(features).astype(np.float32)


def train(features: Any, labels: Sequence[int], config: dict[str, Any] | None = None) -> Any:
    """Fit a standardized subspace-projected RBF-SVM on extracted features.

    Uses randomized orthogonal PCA projection on large feature matrices to eliminate
    correlated HOG redundancy and achieve sub-millisecond camera inference without
    the deprecated 5-fold Platt `SVC(probability=True)` bottleneck.
    """
    settings = _classical_config(config)
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    if x.ndim != 2 or len(x) != len(y) or len(y) == 0:
        raise ValueError("features and labels must be non-empty and have matching lengths")
    if len(set(y.tolist())) < 2:
        raise ValueError("labels must contain at least two distinct classes")

    steps: list[tuple[str, Any]] = [("scaler", StandardScaler(with_std=False))]
    max_components = int(settings.get("pca_components", 320))
    if max_components > 0 and x.shape[0] >= 64 and x.shape[1] > max_components:
        n_comp = min(max_components, x.shape[0] - 1, x.shape[1])
        steps.append(("pca", PCA(n_components=n_comp, svd_solver="randomized", random_state=42)))

    steps.append(
        (
            "svc",
            SVC(
                kernel=str(settings.get("svm_kernel", "rbf")),
                C=float(settings.get("svm_c", 10.0)),
                gamma=settings.get("svm_gamma", "scale"),
                class_weight="balanced",
                decision_function_shape="ovr",
                cache_size=1024,
                random_state=42,
            ),
        )
    )
    model = Pipeline(steps)
    model.fit(x, y)

    # Store L2-normalized class prototypes in latent space for fast Open-Set clutter rejection
    latent = model[:-1].transform(x)
    norms = np.linalg.norm(latent, axis=1, keepdims=True) + 1e-6
    latent_unit = latent / norms
    classes = model.steps[-1][1].classes_
    centroids = np.vstack(
        [
            latent_unit[y == cls].mean(axis=0)
            for cls in classes
        ]
    )
    centroids = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-6)
    model._ood_centroids = centroids.astype(np.float32)
    return model


def train_sign_gate(
    pos_features: Any,
    neg_features: Any,
    config: dict[str, Any] | None = None,
) -> Any:
    """Train a binary Sign (1) vs Background (0) classifier on extracted crop features."""
    settings = _classical_config(config)
    x_pos = np.asarray(pos_features, dtype=np.float32)
    x_neg = np.asarray(neg_features, dtype=np.float32)
    if x_pos.ndim != 2 or x_neg.ndim != 2 or len(x_pos) == 0 or len(x_neg) == 0:
        raise ValueError("pos_features and neg_features must be non-empty 2D arrays")

    x = np.vstack([x_pos, x_neg])
    y = np.concatenate([np.ones(len(x_pos), dtype=np.int32), np.zeros(len(x_neg), dtype=np.int32)])

    steps: list[tuple[str, Any]] = [("scaler", StandardScaler(with_std=False))]
    gate_pca = int(settings.get("gate_pca_components", 128))
    if gate_pca > 0 and x.shape[0] >= 32 and x.shape[1] > gate_pca:
        n_comp = min(gate_pca, x.shape[0] - 1, x.shape[1])
        steps.append(("pca", PCA(n_components=n_comp, svd_solver="randomized", random_state=42)))

    steps.append(
        (
            "svc",
            SVC(
                kernel=str(settings.get("gate_kernel", "rbf")),
                C=float(settings.get("gate_c", 4.0)),
                gamma="scale",
                class_weight="balanced",
                cache_size=512,
                random_state=42,
            ),
        )
    )
    gate = Pipeline(steps)
    return gate.fit(x, y)


def predict_sign_gate(gate_model: Any, features: Any) -> np.ndarray:
    """Return probability-like Sign-vs-Background score in [0, 1] for each crop."""
    if gate_model is None:
        raise ValueError("gate_model must not be None")
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if hasattr(gate_model, "decision_function"):
        dec = np.asarray(gate_model.decision_function(x), dtype=np.float32)
        return (1.0 / (1.0 + np.exp(-np.clip(dec * 2.0, -30.0, 30.0)))).astype(np.float32)
    if hasattr(gate_model, "predict_proba"):
        return np.asarray(gate_model.predict_proba(x)[:, 1], dtype=np.float32)
    return np.asarray(gate_model.predict(x), dtype=np.float32)


def _scores_to_probabilities(scores: np.ndarray, n_classes: int) -> np.ndarray:
    if scores.ndim == 1:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(scores * 2.2, -30.0, 30.0)))
        return np.stack([1.0 - p1, p1], axis=1).astype(np.float32)
    # In sklearn OVR SVC, scores represent vote count in [0, K-1] + fractional margin.
    # Normalizing by max(1, K-1) maps scores to [0, 1] before temperature softmax.
    norm_scores = scores / max(1.0, float(n_classes - 1))
    scaled = (norm_scores - norm_scores.max(axis=1, keepdims=True)) * 14.0
    exp_s = np.exp(np.clip(scaled, -40.0, 0.0))
    return (exp_s / np.maximum(exp_s.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def predict(model: Any, features: Any, top_k: int = 5) -> dict[str, Any]:
    """Predict class labels, open-set prototype similarity, and Top-K probabilities."""
    if model is None:
        raise ValueError("model must be trained before prediction")
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)

    labels = model.predict(x)
    result: dict[str, Any] = {"labels": labels, "predictions": labels}

    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "steps"):
        classes = getattr(model.steps[-1][1], "classes_", None)
    n_classes = len(classes) if classes is not None else 2

    # Compute Open-Set cosine similarity to predicted class prototype if available
    proto_sim: np.ndarray | None = None
    centroids = getattr(model, "_ood_centroids", None)
    if centroids is not None and hasattr(model, "__getitem__") and classes is not None:
        latent = model[:-1].transform(x)
        latent_unit = latent / (np.linalg.norm(latent, axis=1, keepdims=True) + 1e-6)
        sim_matrix = latent_unit @ centroids.T
        cls_list = list(classes)
        pred_indices = [cls_list.index(lbl) for lbl in labels]
        proto_sim = sim_matrix[np.arange(len(labels)), pred_indices].astype(np.float32)
        result["prototype_similarity"] = proto_sim

    probabilities: np.ndarray | None = None
    if hasattr(model, "decision_function"):
        dec = np.asarray(model.decision_function(x), dtype=np.float32)
        probabilities = _scores_to_probabilities(dec, n_classes=n_classes)
    elif hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)

    if probabilities is not None:
        if classes is None:
            classes = np.arange(probabilities.shape[1])
        classes = np.asarray(classes)
        result["probabilities"] = probabilities
        base_prob = probabilities.max(axis=1)
        if proto_sim is not None and n_classes > 4:
            sim_score = np.clip((proto_sim - 0.05) / 0.55, 0.0, 1.0)
            result["confidence"] = np.clip(0.65 * base_prob + 0.35 * sim_score, 0.0, 0.999)
        else:
            result["confidence"] = base_prob
        k = min(int(top_k), probabilities.shape[1])
        top_idx = np.argsort(-probabilities, axis=1)[:, :k]
        result["top_k_classes"] = classes[top_idx]
        result["top_k_scores"] = np.take_along_axis(probabilities, top_idx, axis=1)
    else:
        result["confidence"] = np.ones(len(labels), dtype=np.float32)
    return result


@dataclass
class CandidateBox:
    """Geometry- and material-verified traffic sign candidate box."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    shape_type: str = "sign"
    dominant_color: str = "red"
    material_score: float = 0.0

    def as_xyxy(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def _nms_boxes(candidates: list[dict[str, Any]], iou_threshold: float = 0.40) -> list[dict[str, Any]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        ax1, ay1, ax2, ay2 = cand["bbox"]
        area_a = max(1.0, float((ax2 - ax1) * (ay2 - ay1)))
        suppress = False
        for prev in kept:
            bx1, by1, bx2, by2 = prev["bbox"]
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter <= 0:
                continue
            area_b = max(1.0, float((bx2 - bx1) * (by2 - by1)))
            iou = inter / (area_a + area_b - inter)
            containment = inter / min(area_a, area_b)
            if iou > iou_threshold or containment > 0.82:
                suppress = True
                break
        if not suppress:
            kept.append(cand)
    return kept


def _classify_contour_geometry(contour: np.ndarray, w: int, h: int, area: float) -> tuple[str, float]:
    """Classify contour shape using true contour area, perimeter, and hull solidity."""
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 1.0:
        return "irregular", 0.0
    circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(np.clip(area / max(hull_area, 1.0), 0.0, 1.0))
    aspect = min(w, h) / max(w, h, 1)

    approx = cv2.approxPolyDP(contour, 0.042 * perimeter, True)
    vertices = len(approx)

    if circularity >= 0.68 and aspect >= 0.68 and solidity >= 0.82:
        geo_score = 0.45 * min(circularity / 0.85, 1.0) + 0.30 * solidity + 0.25 * aspect
        return "circle_octagon", float(np.clip(geo_score, 0.0, 1.0))
    if vertices == 3 and aspect >= 0.62 and solidity >= 0.78:
        geo_score = 0.50 * solidity + 0.35 * aspect + 0.15 * min(circularity / 0.60, 1.0)
        return "triangle", float(np.clip(geo_score, 0.0, 1.0))
    if vertices in (4, 5) and aspect >= 0.45 and solidity >= 0.82:
        geo_score = 0.48 * solidity + 0.32 * aspect + 0.20 * min(area / max(float(w * h), 1.0), 1.0)
        return "rect_diamond", float(np.clip(geo_score, 0.0, 1.0))
    if solidity >= 0.76 and aspect >= 0.58 and circularity >= 0.48:
        geo_score = 0.40 * solidity + 0.35 * aspect + 0.25 * circularity
        return "polygon", float(np.clip(geo_score, 0.0, 1.0))
    return "irregular", float(np.clip(0.25 * solidity + 0.25 * aspect, 0.0, 0.45))


def _detect_candidates_single_view(
    view_rgb: np.ndarray,
    full_w: int,
    full_h: int,
    offset_x: int = 0,
    offset_y: int = 0,
    max_work_dim: int = 640,
    min_area_ratio: float = 0.00018,
    max_area_ratio: float = 0.35,
    min_side: int = 13,
) -> list[dict[str, Any]]:
    """Run color-material + geometry proposal on one view or tile and map to full-scene coords."""
    view_h, view_w = view_rgb.shape[:2]
    max_dim = max(view_h, view_w)
    scale = float(max_work_dim) / max_dim if max_dim > max_work_dim else 1.0
    work_rgb = (
        cv2.resize(view_rgb, (int(round(view_w * scale)), int(round(view_h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else view_rgb
    )
    height, width = work_rgb.shape[:2]
    full_area_scaled = float(full_w * full_h) * (scale * scale)
    eff_min_side = max(7, int(round(min_side * scale)))

    surface = compute_surface_material_map(work_rgb)
    material_map = surface["material_score"]
    rim_map = surface["rim_contrast"]

    color_channels = [
        ("red", surface["red_mask"]),
        ("blue", surface["blue_mask"]),
        ("yellow", surface["yellow_mask"]),
    ]

    k_close_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    raw_candidates: list[dict[str, Any]] = []
    inv_scale = 1.0 / scale
    for color_name, raw_mask in color_channels:
        bridged = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close_small, iterations=1)
        bridged = cv2.morphologyEx(bridged, cv2.MORPH_CLOSE, k_close_med, iterations=1)

        contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < eff_min_side:
                continue
            box_area = float(w * h)
            if box_area < full_area_scaled * min_area_ratio or box_area > full_area_scaled * max_area_ratio:
                continue
            aspect = min(w, h) / max(w, h, 1)
            if aspect < 0.45:
                continue

            contour_area = float(cv2.contourArea(contour))
            if contour_area < max(45.0, full_area_scaled * min_area_ratio * 0.65):
                continue

            hull = cv2.convexHull(contour)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(np.clip(contour_area / max(hull_area, 1.0), 0.0, 1.0))

            shape_type, geo_score = _classify_contour_geometry(contour, w, h, contour_area)
            if shape_type == "irregular" and geo_score < 0.38:
                continue

            mat_roi = material_map[y : y + h, x : x + w]
            rim_roi = rim_map[y : y + h, x : x + w]
            mat_score = float(mat_roi.max() * 0.45 + mat_roi.mean() * 0.55) if mat_roi.size else 0.0
            edge_score = float(rim_roi.max() * 0.45 + rim_roi.mean() * 0.55) if rim_roi.size else 0.0

            global_center_y = offset_y + (y + h * 0.5) * inv_scale
            vertical_prior = 1.0 if global_center_y <= full_h * 0.84 else 0.80
            total_score = float(
                np.clip((0.44 * geo_score + 0.36 * mat_score + 0.20 * edge_score) * vertical_prior, 0.0, 1.0)
            )
            if total_score < 0.36:
                continue

            nx1 = offset_x + int(round(x * inv_scale))
            ny1 = offset_y + int(round(y * inv_scale))
            nw = int(round(w * inv_scale))
            nh = int(round(h * inv_scale))
            if min(nw, nh) < min_side:
                continue
            pad_x = max(1, int(round(nw * 0.06)))
            pad_y = max(1, int(round(nh * 0.06)))
            x1 = max(0, nx1 - pad_x)
            y1 = max(0, ny1 - pad_y)
            x2 = min(full_w, nx1 + nw + pad_x)
            y2 = min(full_h, ny1 + nh + pad_y)

            raw_candidates.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "score": round(total_score, 4),
                    "material_score": round(mat_score, 4),
                    "geometry_score": round(geo_score, 4),
                    "solidity": round(solidity, 4),
                    "shape_type": shape_type,
                    "dominant_color": color_name,
                    "area": round(contour_area * inv_scale * inv_scale, 1),
                }
            )
    return raw_candidates


def detect_candidates(
    image: Any,
    min_area_ratio: float = 0.00018,
    max_area_ratio: float = 0.35,
    min_side: int = 13,
    max_candidates: int = 20,
    multi_scale: bool = False,
) -> list[dict[str, Any]]:
    """Detect geometrically valid traffic-sign candidates.

    When `multi_scale=True` (Step C), combines a 960px full-scene pass with native-resolution
    overlapping tiles across the upper horizon band so small distant signs (<32px) are preserved.
    """
    rgb = _to_rgb_uint8(image)
    orig_h, orig_w = rgb.shape[:2]

    if not multi_scale:
        raw_candidates = _detect_candidates_single_view(
            rgb,
            full_w=orig_w,
            full_h=orig_h,
            max_work_dim=640,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            min_side=min_side,
        )
        return _nms_boxes(raw_candidates, iou_threshold=0.40)[:max_candidates]

    all_candidates = _detect_candidates_single_view(
        rgb,
        full_w=orig_w,
        full_h=orig_h,
        max_work_dim=960,
        min_area_ratio=min_area_ratio,
        max_area_ratio=max_area_ratio,
        min_side=max(10, min_side - 2),
    )

    # Native-resolution overlapping tiles on upper 72% horizon band for distant small signs
    if orig_w >= 720 or orig_h >= 540:
        band_h = int(round(orig_h * 0.72))
        mid_x = orig_w // 2
        overlap_x = max(48, int(round(orig_w * 0.08)))
        tiles = [
            (0, 0, min(orig_w, mid_x + overlap_x), band_h),
            (max(0, mid_x - overlap_x), 0, orig_w, band_h),
        ]
        for tx1, ty1, tx2, ty2 in tiles:
            tile_rgb = rgb[ty1:ty2, tx1:tx2]
            if tile_rgb.size == 0:
                continue
            all_candidates.extend(
                _detect_candidates_single_view(
                    tile_rgb,
                    full_w=orig_w,
                    full_h=orig_h,
                    offset_x=tx1,
                    offset_y=ty1,
                    max_work_dim=1280,
                    min_area_ratio=min_area_ratio * 0.65,
                    max_area_ratio=max_area_ratio,
                    min_side=max(10, min_side - 3),
                )
            )

    return _nms_boxes(all_candidates, iou_threshold=0.40)[:max_candidates]


class ClassicalTrafficSignClassifier:
    """Multi-scale HOG + Concentric HSV/CIE-LAB + RBF-SVM traffic-sign classifier."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        class_names: Sequence[str] | None = None,
        class_codes: Sequence[str] | None = None,
    ) -> None:
        self.config = config or {}
        self.model: Any = None
        self.sign_gate: Any = None
        self.gate_threshold: float = 0.50
        self.use_multi_scale_proposal: bool = False
        self.class_names: list[str] = list(class_names or self.config.get("class_names", []))
        self.class_codes: list[str] = list(class_codes or self.config.get("class_codes", []))

    def get_class_name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"Class {class_id}"

    def get_class_code(self, class_id: int) -> str:
        if 0 <= class_id < len(self.class_codes):
            return self.class_codes[class_id]
        return f"ID-{class_id:02d}"

    def extract_features(self, images: Sequence[Any]) -> np.ndarray:
        return extract_features(images, self.config)

    def train(self, images: Sequence[Any], labels: Sequence[int]) -> Any:
        self.model = train(self.extract_features(images), labels, self.config)
        return self.model

    def predict(self, images: Sequence[Any], top_k: int = 5) -> dict[str, Any]:
        if self.model is None:
            raise ValueError("classifier must be trained before prediction")
        out = predict(self.model, self.extract_features(images), top_k=top_k)
        labels = [int(lbl) for lbl in out["labels"]]
        out["class_names"] = [self.get_class_name(lbl) for lbl in labels]
        out["class_codes"] = [self.get_class_code(lbl) for lbl in labels]
        return out


def _is_qcvn_color_compatible(qcvn_code: str, dominant_color: str) -> bool:
    """Verify that predicted QCVN sign group matches physical retroreflective color."""
    prefix = qcvn_code.split(".")[0].upper()
    if prefix == "P":  # Biển báo cấm: bắt buộc có viền/nền Đỏ (hoặc xanh đỏ như P.130/P.131a)
        return dominant_color in {"red", "blue"}
    if prefix in {"R", "I"}:  # Biển hiệu lệnh / chỉ dẫn: nền Xanh lam
        return dominant_color == "blue"
    if prefix == "W":  # Biển cảnh báo nguy hiểm: viền Đỏ hoặc nền Vàng
        return dominant_color in {"red", "yellow"}
    return True


def recognize_scene(
    image: Any,
    classifier: ClassicalTrafficSignClassifier | None = None,
    min_confidence: float = 0.42,
    max_candidates: int = 20,
    multi_scale: bool | None = None,
    sign_gate: Any = None,
    gate_threshold: float | None = None,
) -> dict[str, Any]:
    """End-to-end scene detection + sign recognition with optional Sign/Bg gate & multi-scale proposal."""
    t0 = time.perf_counter()
    rgb = _to_rgb_uint8(image)
    use_ms = bool(
        multi_scale
        if multi_scale is not None
        else getattr(classifier, "use_multi_scale_proposal", False)
    )
    eff_gate = sign_gate if sign_gate is not None else getattr(classifier, "sign_gate", None)
    eff_gate_thresh = float(
        gate_threshold
        if gate_threshold is not None
        else getattr(classifier, "gate_threshold", 0.50)
    )

    t_prop0 = time.perf_counter()
    candidates = detect_candidates(rgb, max_candidates=max_candidates, multi_scale=use_ms)
    proposal_ms = (time.perf_counter() - t_prop0) * 1000.0

    detections: list[dict[str, Any]] = []
    classify_ms = 0.0
    if candidates and classifier is not None and classifier.model is not None:
        t_cls0 = time.perf_counter()
        crops = []
        valid_cands = []
        for cand in candidates:
            x1, y1, x2, y2 = cand["bbox"]
            crop = rgb[y1:y2, x1:x2]
            if crop.size > 0 and min(crop.shape[:2]) >= 8:
                crops.append(crop)
                valid_cands.append(cand)
        if crops:
            crop_features = classifier.extract_features(crops)
            if eff_gate is not None:
                gate_scores = predict_sign_gate(eff_gate, crop_features)
                keep_idx = [i for i, gs in enumerate(gate_scores) if float(gs) >= eff_gate_thresh]
            else:
                gate_scores = np.ones(len(crops), dtype=np.float32)
                keep_idx = list(range(len(crops)))

            if keep_idx:
                kept_features = crop_features[keep_idx]
                pred = predict(classifier.model, kept_features, top_k=3)
                proto_sims = pred.get("prototype_similarity", np.ones(len(keep_idx), dtype=np.float32))
                n_classes = len(getattr(classifier.model, "classes_", []))
                for out_i, orig_idx in enumerate(keep_idx):
                    cand = valid_cands[orig_idx]
                    cls_id = int(pred["labels"][out_i])
                    code = classifier.get_class_code(cls_id)
                    svm_conf = float(pred["confidence"][out_i])
                    proto_sim = float(proto_sims[out_i])
                    g_score = float(gate_scores[orig_idx])

                    if n_classes > 4 and proto_sim < 0.24:
                        continue
                    if not _is_qcvn_color_compatible(code, cand.get("dominant_color", "")):
                        continue

                    combined_conf = (
                        float(0.55 * svm_conf + 0.25 * g_score + 0.20 * float(cand["score"]))
                        if eff_gate is not None
                        else float(0.70 * svm_conf + 0.30 * float(cand["score"]))
                    )
                    if combined_conf < min_confidence:
                        continue
                    top3 = []
                    if "top_k_classes" in pred:
                        for k_cls, k_prob in zip(pred["top_k_classes"][out_i], pred["top_k_scores"][out_i]):
                            cid = int(k_cls)
                            top3.append(
                                {
                                    "class_id": cid,
                                    "code": classifier.get_class_code(cid),
                                    "name": classifier.get_class_name(cid),
                                    "probability": round(float(k_prob), 4),
                                }
                            )
                    detections.append(
                        {
                            **cand,
                            "class_id": cls_id,
                            "code": code,
                            "label": classifier.get_class_name(cls_id),
                            "svm_confidence": round(svm_conf, 4),
                            "gate_score": round(g_score, 4),
                            "prototype_similarity": round(proto_sim, 3),
                            "confidence": round(combined_conf, 4),
                            "top_k": top3,
                        }
                    )
        classify_ms = (time.perf_counter() - t_cls0) * 1000.0
    else:
        for cand in candidates:
            detections.append(
                {
                    **cand,
                    "class_id": -1,
                    "code": "CAND",
                    "label": f"Ứng viên ({cand['dominant_color']}/{cand['shape_type']})",
                    "svm_confidence": 0.0,
                    "confidence": cand["score"],
                    "top_k": [],
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "num_candidates": len(candidates),
        "detections": detections,
        "proposal_ms": round(proposal_ms, 2),
        "classify_ms": round(classify_ms, 2),
        "inference_ms": round(total_ms, 2),
    }
