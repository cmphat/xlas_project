"""Generate a 300-DPI 8-panel forensic surveillance & surface-discrimination figure.

Directly contrasts:
- Row 1 (Full-Scene Surveillance): Raw street frame -> Color Constancy + Bilateral + CLAHE ->
  Retroreflective Surface Material Heatmap -> Geometric + NMS Target Lock with QCVN Label.
- Row 2 (Macro Crop Inspection): Raw vs Restored 64x64 Sign Crop -> Concentric Core/Rim Zones ->
  Scharr/HOG Structural Gradient Energy -> Top-3 SVM Classification & Clutter Rejection.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.classical import ClassicalTrafficSignClassifier, recognize_scene
from src.preprocessing.pipeline import (
    apply_clahe,
    correct_color_cast,
    inspect_preprocessing_stages,
    resize_letterbox,
    sharpen_detail,
)
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _find_best_demo_image(dataset_dir: Path) -> tuple[Path, list[int] | None]:
    """Pick a clear urban street image with a visible traffic sign if none is forced."""
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    best_path = next(images_dir.glob("*.jpg"))
    best_box = None
    best_area = 0.0
    for img_path in sorted(images_dir.glob("*.jpg"))[:250]:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        lines = [ln.split() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 5]
        if not lines:
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        for parts in lines:
            _, xc, yc, bw, bh = map(float, parts)
            area = (bw * w) * (bh * h)
            if 1200 <= area <= 16000 and area > best_area:
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))
                best_area = area
                best_path = img_path
                best_box = [x1, y1, x2, y2]
    return best_path, best_box


def _gt_box_for_image(image_path: Path, width: int, height: int) -> list[int] | None:
    lbl_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    if not lbl_path.exists():
        return None
    lines = [ln.split() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 5]
    if not lines:
        return None
    _, xc, yc, bw, bh = map(float, lines[0])
    pad_x, pad_y = int(bw * width * 0.08), int(bh * height * 0.08)
    return [
        max(0, int((xc - bw / 2) * width) - pad_x),
        max(0, int((yc - bh / 2) * height) - pad_y),
        min(width, int((xc + bw / 2) * width) + pad_x),
        min(height, int((yc + bh / 2) * height) + pad_y),
    ]


def _draw_detections_rgb(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    canvas = image.copy()
    thick = max(2, image.shape[1] // 380)
    for det in detections[:6]:
        x1, y1, x2, y2 = det["bbox"]
        col = (231, 76, 60) if det.get("dominant_color") == "red" else (41, 128, 185) if det.get("dominant_color") == "blue" else (243, 156, 18)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        tag = f"{det.get('code', 'SIGN')} ({det.get('confidence', 0.0)*100:.0f}%)"
        cv2.rectangle(canvas, (x1, max(0, y1 - 22)), (min(canvas.shape[1], x1 + len(tag) * 9 + 8), y1), col, -1)
        cv2.putText(canvas, tag, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None)
    parser.add_argument("--dataset-dir", default="data/archive/archive")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/classical_svm.pkl")
    parser.add_argument("--output", default="outputs/figures/preprocessing_comparison.png")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if args.image:
        img_path = Path(args.image)
        raw = np.asarray(Image.open(img_path).convert("RGB"))
        roi_box = _gt_box_for_image(img_path, raw.shape[1], raw.shape[0])
    else:
        img_path, roi_box = _find_best_demo_image(dataset_dir)
        raw = np.asarray(Image.open(img_path).convert("RGB"))

    report = inspect_preprocessing_stages(raw)
    conditioned = report["stages"]["conditioned"]
    surface = report["surface"]
    q0, q1 = report["quality_before"], report["quality_after"]

    clf: ClassicalTrafficSignClassifier | None = None
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        with ckpt_path.open("rb") as handle:
            loaded = pickle.load(handle)
            if isinstance(loaded, ClassicalTrafficSignClassifier):
                clf = loaded

    scene_res = recognize_scene(conditioned, classifier=clf, min_confidence=0.42)
    detections = scene_res["detections"]
    if roi_box is None and detections:
        roi_box = detections[0]["bbox"]
    if roi_box is None:
        h, w = raw.shape[:2]
        roi_box = [w // 3, h // 4, 2 * w // 3, 3 * h // 4]

    rx1, ry1, rx2, ry2 = roi_box
    crop_raw = raw[ry1:ry2, rx1:rx2]
    crop_raw_64 = resize_letterbox(crop_raw, (64, 64))
    crop_restored_64 = sharpen_detail(apply_clahe(correct_color_cast(crop_raw_64), clip_limit=2.2, tile_grid_size=(4, 4)))
    side_by_side_crop = np.concatenate([crop_raw_64, np.full((64, 4, 3), 255, dtype=np.uint8), crop_restored_64], axis=1)

    # Concentric Core vs Rim visualization
    yy, xx = np.ogrid[:64, :64]
    rr = np.sqrt(((xx - 31.5) / 31.5) ** 2 + ((yy - 31.5) / 31.5) ** 2)
    zones_vis = (crop_restored_64.astype(np.float32) * 0.45).astype(np.uint8)
    zones_vis[rr <= 0.56] = np.clip(crop_restored_64[rr <= 0.56] * 0.8 + np.array([0, 45, 0]), 0, 255).astype(np.uint8)
    rim_band = (rr > 0.52) & (rr <= 0.96)
    zones_vis[rim_band] = np.clip(crop_restored_64[rim_band] * 0.8 + np.array([55, 0, 0]), 0, 255).astype(np.uint8)
    zones_vis[rr > 0.96] = (crop_restored_64[rr > 0.96] * 0.20).astype(np.uint8)

    # Structural gradient energy on conditioned 64x64 crop
    gray64 = cv2.cvtColor(crop_restored_64, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Scharr(gray64, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray64, cv2.CV_32F, 0, 1)
    grad64 = np.sqrt(gx * gx + gy * gy)

    raw_boxed = raw.copy()
    cv2.rectangle(raw_boxed, (rx1, ry1), (rx2, ry2), (0, 255, 128), max(2, raw.shape[1] // 360))
    det_vis = _draw_detections_rgb(conditioned, detections)

    fig, axes = plt.subplots(2, 4, figsize=(20, 9.8))
    fig.suptitle(
        f"GIÁM ĐỊNH TIỀN XỬ LÝ CHUẨN MÀU, PHÂN BIỆT CHẤT LIỆU PHẢN QUANG & ĐỊNH DANH BIỂN BÁO ({img_path.name} — {q0['width']}x{q0['height']})",
        fontsize=13.5,
        fontweight="bold",
    )

    axes[0, 0].imshow(raw_boxed)
    axes[0, 0].set_title(
        f"1. Ảnh gốc ({q0['width']}x{q0['height']})\nSharpness: {q0['sharpness_laplacian']} | Lệch màu: {q0['color_cast_index']}",
        fontsize=10,
        fontweight="bold",
    )
    axes[0, 0].axis("off")

    axes[0, 1].imshow(conditioned)
    axes[0, 1].set_title(
        f"2. Chuẩn màu + Bilateral + CLAHE LAB\nSharpness: {q1['sharpness_laplacian']} | Contrast: {q1['contrast_rms']}",
        fontsize=10,
        fontweight="bold",
    )
    axes[0, 1].axis("off")

    im_mat = axes[0, 2].imshow(surface["material_score"], cmap="turbo", vmin=0.0, vmax=1.0)
    axes[0, 2].set_title(
        "3. Bản đồ Chất liệu Phản quang QCVN\n(Tách kim loại phản quang vs cây/áo mưa)",
        fontsize=9.8,
        fontweight="bold",
    )
    axes[0, 2].axis("off")
    fig.colorbar(im_mat, ax=axes[0, 2], fraction=0.042, pad=0.02)

    axes[0, 3].imshow(det_vis)
    axes[0, 3].set_title(
        f"4. Kiểm định Hình học + NMS + Nhận dạng\nPhát hiện: {len(detections)} biển | Tổng trễ: {scene_res['inference_ms']} ms",
        fontsize=10,
        fontweight="bold",
    )
    axes[0, 3].axis("off")

    axes[1, 0].imshow(side_by_side_crop)
    axes[1, 0].set_title(
        f"5. Macro ROI ({rx2-rx1}x{ry2-ry1}px -> 64x64 Letterbox)\nTrái: Gốc | Phải: Chuẩn màu + Khôi phục nét",
        fontsize=10,
        fontweight="bold",
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(zones_vis)
    axes[1, 1].set_title(
        "6. Mặt nạ Phổ màu Đồng tâm (HSV + CIE-LAB)\nTâm (Ký hiệu) | Vành (Viền) | Triệt nhiễu 4 góc",
        fontsize=10,
        fontweight="bold",
    )
    axes[1, 1].axis("off")

    im_grad = axes[1, 2].imshow(grad64, cmap="magma")
    axes[1, 2].set_title(
        "7. Trường Biên Độ Sắc Cạnh (Scharr / Multi-HOG)\nBắt cấu trúc viền hình học & ký hiệu nội vùng",
        fontsize=10,
        fontweight="bold",
    )
    axes[1, 2].axis("off")
    fig.colorbar(im_grad, ax=axes[1, 2], fraction=0.046, pad=0.03)

    axes[1, 3].axis("off")
    if clf is not None and clf.model is not None:
        pred_roi = clf.predict([crop_raw], top_k=3)
        top_codes = [clf.get_class_code(int(c)) for c in pred_roi["top_k_classes"][0]]
        top_names = [clf.get_class_name(int(c))[:26] for c in pred_roi["top_k_classes"][0]]
        top_probs = [float(s) * 100.0 for s in pred_roi["top_k_scores"][0]]
        ax_bar = axes[1, 3]
        ax_bar.axis("on")
        y_pos = np.arange(len(top_codes))[::-1]
        bars = ax_bar.barh(y_pos, top_probs, color=["#1e8449", "#2980b9", "#7f8c8d"][: len(top_codes)], height=0.52)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([f"{c}\n{n}" for c, n in zip(top_codes, top_names)], fontsize=8.8)
        ax_bar.set_xlim(0, 112)
        ax_bar.set_xlabel("Độ tin cậy (%)")
        for b, p in zip(bars, top_probs):
            ax_bar.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{p:.1f}%", va="center", fontweight="bold")
        ax_bar.set_title("8. Kết quả Định danh Top-3 (RBF-SVM)\nPhân loại chuẩn theo QCVN 41:2019", fontsize=10, fontweight="bold")
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        axes[1, 3].text(0.5, 0.5, "Chưa nạp checkpoint SVM", ha="center", va="center", fontsize=12)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
