"""Comprehensive automated test suite for the upgraded dev-minh surveillance pipeline."""

from __future__ import annotations

import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import pytest

from src.models.classical import (
    ClassicalTrafficSignClassifier,
    _classify_contour_geometry,
    detect_candidates,
    extract_features,
    predict_sign_gate,
    recognize_scene,
    train_sign_gate,
)
from src.evaluation.detection_metrics import (
    compute_detection_map,
    evaluate_proposals_by_size,
)
from src.preprocessing.dodg_clbp import extract_dodg_clbp_features
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    export_comparison_table,
    find_top_confused_pairs,
)
from src.preprocessing.pipeline import (
    apply_clahe,
    augment_image,
    compute_surface_material_map,
    correct_color_cast,
    denoise_image,
    inspect_preprocessing_stages,
    normalize_image,
    resize_image,
    resize_letterbox,
    run_preprocessing_pipeline,
)


def _synthetic_sign_scene() -> np.ndarray:
    """Create a street-like RGB frame containing a sharp QCVN red-rimmed circular sign and dull clutter."""
    scene = np.full((240, 320, 3), (118, 124, 128), dtype=np.uint8)
    # Add noisy foliage-like texture on right side
    rng = np.random.default_rng(42)
    scene[40:180, 210:305] = rng.integers(55, 115, size=(140, 95, 3), dtype=np.uint8)

    # Draw a clean retroreflective prohibition sign (red outer disc + white core + black symbol)
    yy, xx = np.ogrid[:240, :320]
    dist = np.sqrt((xx - 95) ** 2 + (yy - 90) ** 2)
    scene[dist <= 30] = (225, 28, 32)
    scene[dist <= 21] = (246, 246, 246)
    scene[(np.abs(yy - 90) <= 4) & (np.abs(xx - 95) <= 13)] = (25, 25, 25)
    return scene


def test_color_constancy_reduces_yellow_cast() -> None:
    neutral = np.full((64, 64, 3), 140, dtype=np.uint8)
    cast = neutral.copy()
    cast[..., 0] = 175  # strong warm/yellow-red cast
    cast[..., 2] = 95
    restored = correct_color_cast(cast)
    before_spread = float(np.std(cast.mean(axis=(0, 1))))
    after_spread = float(np.std(restored.mean(axis=(0, 1))))
    assert after_spread < before_spread * 0.5


def test_surface_material_discriminates_sign_vs_foliage() -> None:
    scene = _synthetic_sign_scene()
    surf = compute_surface_material_map(scene)
    sign_score = float(surf["material_score"][65:115, 70:120].mean())
    foliage_score = float(surf["material_score"][65:155, 220:295].mean())
    assert sign_score > foliage_score * 2.0


def test_Directional_sign_no_horizontal_flip_by_default() -> None:
    asym = np.zeros((32, 32, 3), dtype=np.uint8)
    asym[:, :8] = 250  # bright bar strictly on left side
    out = augment_image(asym, rotation_deg=0.0, brightness_delta=0.0)
    assert out[:, :8].mean() > out[:, -8:].mean() * 5.0


def test_preprocessing_pipeline_preserves_shapes_and_float_range() -> None:
    scene = _synthetic_sign_scene()
    letter = resize_letterbox(scene, (64, 64))
    assert letter.shape == (64, 64, 3)
    normed = run_preprocessing_pipeline(scene, {"image": {"width": 64, "height": 64, "preserve_aspect_ratio": True}})
    assert normed.shape == (64, 64, 3)
    assert 0.0 <= float(normed.min()) <= float(normed.max()) <= 1.0
    stages = inspect_preprocessing_stages(scene)
    assert "conditioned" in stages["stages"]
    assert stages["quality_after"]["width"] == 320


def test_candidate_detector_and_multiscale_svm_end_to_end() -> None:
    scene = _synthetic_sign_scene()
    cands = detect_candidates(scene)
    assert len(cands) >= 1
    top = cands[0]
    assert top["dominant_color"] == "red"

    # Train 2-class miniature classifier (red prohibition vs blue mandatory)
    red_crop = scene[58:122, 63:127]
    blue_crop = red_crop.copy()
    blue_crop[..., 0], blue_crop[..., 2] = red_crop[..., 2], red_crop[..., 0]

    clf = ClassicalTrafficSignClassifier(class_names=["Cấm đi ngược chiều", "Hướng đi phải theo"], class_codes=["P.102", "R.301"])
    clf.train([red_crop, red_crop, blue_crop, blue_crop], [0, 0, 1, 1])

    scene_out = recognize_scene(scene, classifier=clf, min_confidence=0.10)
    assert len(scene_out["detections"]) >= 1
    assert scene_out["detections"][0]["code"] == "P.102"


def test_solidity_distinguishes_convex_sign_from_concave_clutter() -> None:
    import cv2

    canvas_circle = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(canvas_circle, (50, 50), 30, 255, -1)
    cnt_circle, _ = cv2.findContours(canvas_circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(cnt_circle[0])
    area_circle = float(cv2.contourArea(cnt_circle[0]))
    shape_c, score_c = _classify_contour_geometry(cnt_circle[0], w, h, area_circle)
    assert shape_c == "circle_octagon"
    assert score_c >= 0.85

    # Concave L-shaped clutter inside a similar 60x60 bounding box
    canvas_l = np.zeros((100, 100), dtype=np.uint8)
    canvas_l[20:80, 20:32] = 255
    canvas_l[68:80, 20:80] = 255
    cnt_l, _ = cv2.findContours(canvas_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xl, yl, wl, hl = cv2.boundingRect(cnt_l[0])
    area_l = float(cv2.contourArea(cnt_l[0]))
    hull_l_area = float(cv2.contourArea(cv2.convexHull(cnt_l[0])))
    assert (area_l / hull_l_area) < 0.60
    shape_l, score_l = _classify_contour_geometry(cnt_l[0], wl, hl, area_l)
    assert shape_l == "irregular"
    assert score_l < 0.45


def test_metrics_and_markdown_export(tmp_path) -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = compute_classification_metrics(y_true, y_pred)
    assert 0.0 <= m["accuracy"] <= 1.0
    cm = compute_confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    assert cm.shape == (3, 3)
    pairs = find_top_confused_pairs(y_true, y_pred, class_names=["A", "B", "C"], class_codes=["C0", "C1", "C2"])
    assert len(pairs) == 2
    md_file = tmp_path / "comp.md"
    export_comparison_table([{"model": "SVM", "acc": m["accuracy"]}], str(md_file))
    assert md_file.exists() and "SVM" in md_file.read_text(encoding="utf-8")


def test_fastapi_endpoints() -> None:
    from fastapi.testclient import TestClient
    from server.app import app

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    scene = _synthetic_sign_scene()
    buf = io.BytesIO()
    Image.fromarray(scene).save(buf, format="JPEG", quality=92)
    r_pred = client.post("/predict", files={"file": ("scene.jpg", buf.getvalue(), "image/jpeg")})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["width"] == 320 and body["height"] == 240
    assert "quality" in body


def test_step_c_multiscale_proposal_and_size_recall() -> None:
    # Build 960x540 street scene with a small 22x22 sign in the upper horizon band
    scene = np.full((540, 960, 3), (125, 130, 135), dtype=np.uint8)
    yy, xx = np.ogrid[:540, :960]
    dist = np.sqrt((xx - 300) ** 2 + (yy - 160) ** 2)
    scene[dist <= 11] = (225, 25, 30)
    scene[dist <= 7] = (245, 245, 245)

    cands_ms = detect_candidates(scene, multi_scale=True)
    assert len(cands_ms) >= 1
    rep = evaluate_proposals_by_size(
        [cands_ms],
        [[{"class_id": 2, "bbox": [289, 149, 311, 171]}]],
        iou_threshold=0.4,
    )
    assert rep["by_size"]["small_lt_32px"]["total"] == 1
    assert rep["by_size"]["small_lt_32px"]["matched"] == 1


def test_step_d_sign_gate_and_voc_map() -> None:
    scene = _synthetic_sign_scene()
    pos_crop = scene[58:122, 63:127]
    neg_crop = scene[50:114, 215:279]
    f_pos = extract_features([pos_crop, pos_crop, pos_crop])
    f_neg = extract_features([neg_crop, neg_crop, neg_crop])
    gate = train_sign_gate(f_pos, f_neg)
    scores = predict_sign_gate(gate, np.vstack([f_pos[:1], f_neg[:1]]))
    assert float(scores[0]) > float(scores[1])

    map_res = compute_detection_map(
        [[{"class_id": 0, "bbox": [63, 58, 127, 122], "confidence": 0.9}]],
        [[{"class_id": 0, "bbox": [63, 58, 127, 122]}]],
        iou_threshold=0.5,
    )
    assert map_res["map"] == 1.0


def test_step_e_dodg_clbp_feature_extraction() -> None:
    scene = _synthetic_sign_scene()
    crop = scene[58:122, 63:127]
    gray = np.mean(crop, axis=2).astype(np.float32)
    v_dodg = extract_dodg_clbp_features(gray)
    assert v_dodg.shape == (176,)
    assert np.isclose(np.linalg.norm(v_dodg), 1.0, atol=1e-4)

    f_base = extract_features([crop], {"use_dodg_clbp": False})
    f_plus = extract_features([crop], {"use_dodg_clbp": True})
    assert f_plus.shape[1] == f_base.shape[1] + 176
