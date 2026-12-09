"""Surveillance-grade Streamlit console for Vietnamese Traffic Sign Recognition."""

from __future__ import annotations

import json
import pickle
import hashlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.classical import ClassicalTrafficSignClassifier, recognize_scene
from src.preprocessing.pipeline import inspect_preprocessing_stages, resize_letterbox
import cv2
from matplotlib import colormaps
import numpy as np
from PIL import Image


def render_sidebar(st: Any) -> dict[str, Any]:
    st.sidebar.header("Trung tâm Điều khiển Quang học")
    mode = st.sidebar.radio(
        "Chế độ Giám sát",
        [
            "Giám sát Toàn cảnh (Phát hiện + Định danh)",
            "Giám định Cận cảnh Biển báo (Crop Top-5)",
        ],
    )
    use_cc = st.sidebar.checkbox("Chuẩn hóa màu Shades-of-Gray", value=True)
    use_clahe = st.sidebar.checkbox("Tăng tương phản CLAHE (CIE-LAB)", value=True)
    use_denoise = st.sidebar.checkbox("Khử nhiễu bảo toàn biên", value=True)
    denoise_method = st.sidebar.selectbox("Thuật toán lọc nhiễu", ["bilateral", "median", "gaussian"])
    use_sharpen = st.sidebar.checkbox("Khôi phục nét chữ số (Unsharp)", value=True)
    min_conf = st.sidebar.slider("Ngưỡng điểm tổng hợp (không phải xác suất)", 0.15, 0.90, 0.42, 0.02)
    model_path = st.sidebar.text_input("Checkpoint mô hình SVM", value="outputs/checkpoints/classical_svm.pkl")
    return {
        "mode": mode,
        "use_color_constancy": use_cc,
        "use_clahe": use_clahe,
        "use_denoise": use_denoise,
        "denoise_method": denoise_method,
        "use_sharpen": use_sharpen,
        "min_confidence": float(min_conf),
        "model_path": model_path,
    }


def render_upload_section(st: Any) -> Any:
    st.subheader("Nguồn Tín hiệu Hình ảnh Độ phân giải Cao")
    col_u, col_c, col_s = st.columns([1.2, 1.0, 1.0])
    with col_u:
        uploaded = st.file_uploader("Tải ảnh giám sát / biển báo (JPG, PNG)", type=["jpg", "jpeg", "png"])
    with col_c:
        camera = st.camera_input("Chụp trực tiếp từ Camera")
    with col_s:
        sample_choice = None
        test_split = Path("outputs/metrics/split_70_15_15/test_files.txt")
        images_dir = Path("data/archive/archive/images")
        if test_split.exists() and images_dir.exists():
            sample_files = ["(Không chọn mẫu)"] + test_split.read_text(encoding="utf-8").split()[:40]
            picked = st.selectbox("Hoặc chọn nhanh ảnh từ Tập Test độc lập", sample_files)
            if picked != "(Không chọn mẫu)" and (images_dir / picked).exists():
                sample_choice = images_dir / picked
    return camera or uploaded or sample_choice


def _load_classifier(path: str) -> ClassicalTrafficSignClassifier | None:
    model_path = Path(path)
    if not model_path.exists():
        return None
    with model_path.open("rb") as handle:
        classifier = pickle.load(handle)
    return classifier if isinstance(classifier, ClassicalTrafficSignClassifier) else None


def _draw_hud(image: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    canvas = image.copy()
    thick = max(2, image.shape[1] // 420)
    palette = {
        "red": (231, 76, 60),
        "blue": (41, 128, 185),
        "yellow": (243, 156, 18),
    }
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det["bbox"]
        col = palette.get(det.get("dominant_color", "red"), (39, 174, 96))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, thick)
        tag = f"#{idx} {det.get('code', 'SIGN')} | score {det.get('confidence', 0.0)*100:.1f}"
        tw = max(120, len(tag) * 9 + 10)
        cv2.rectangle(canvas, (x1, max(0, y1 - 24)), (min(canvas.shape[1], x1 + tw), y1), col, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, max(16, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _load_rgb(source: Any) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, (str, Path)):
        return np.asarray(Image.open(source).convert("RGB"))
    return np.asarray(Image.open(source).convert("RGB"))


def render_prediction_placeholder(st: Any, image: Any, options: dict[str, Any]) -> None:
    rgb = _load_rgb(image)
    forensic = inspect_preprocessing_stages(
        rgb,
        use_color_constancy=bool(options.get("use_color_constancy", True)),
        use_clahe=bool(options.get("use_clahe", True)),
        use_denoise=bool(options.get("use_denoise", True)),
        denoise_method=str(options.get("denoise_method", "bilateral")),
        use_sharpen=bool(options.get("use_sharpen", True)),
    )
    conditioned = forensic["stages"]["conditioned"]
    q_before = forensic["quality_before"]
    q_after = forensic["quality_after"]
    classifier = _load_classifier(options.get("model_path", "outputs/checkpoints/classical_svm.pkl"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Độ phân giải gốc", f"{q_before['width']} × {q_before['height']} px")
    m2.metric(
        "Độ sắc nét (Laplacian)",
        f"{q_after['sharpness_laplacian']:.1f}",
        f"{q_after['sharpness_laplacian'] - q_before['sharpness_laplacian']:+.1f}",
    )
    m3.metric(
        "Độ lệch màu (Color Cast)",
        f"{q_after['color_cast_index']:.2f}",
        f"{q_after['color_cast_index'] - q_before['color_cast_index']:+.2f}",
        delta_color="inverse",
    )
    m4.metric("Thời gian Tiền xử lý", f"{forensic['latency_ms']:.1f} ms")

    tab_hud, tab_stages, tab_eval = st.tabs(
        [
            "🎯 Dự đoán thử nghiệm",
            "🔬 Giám định Chuỗi Tiền xử lý Trung gian",
            "📊 Báo cáo Thực nghiệm Hệ thống",
        ]
    )

    with tab_hud:
        is_crop_mode = "Crop" in str(options.get("mode", ""))
        if is_crop_mode:
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.image(resize_letterbox(conditioned, (256, 256)), caption="Ảnh Biển báo Chuẩn hóa Letterbox", use_container_width=True)
            with c2:
                if classifier is None:
                    st.warning("Chưa tìm thấy checkpoint `classical_svm.pkl`. Hãy chạy `python scripts/train_classical.py`.")
                else:
                    pred = classifier.predict([rgb], top_k=5)
                    rows = []
                    for rank, (cid, prob) in enumerate(zip(pred["top_k_classes"][0], pred["top_k_scores"][0]), start=1):
                        cid_i = int(cid)
                        rows.append(
                            {
                                "Hạng": rank,
                                "Mã QCVN": classifier.get_class_code(cid_i),
                                "Tên Biển báo Tiếng Việt": classifier.get_class_name(cid_i),
                                "Điểm SVM (0–100)": round(float(prob) * 100.0, 2),
                            }
                        )
                    st.info(f"Gợi ý lớp cao nhất: **{rows[0]['Mã QCVN']} — {rows[0]['Tên Biển báo Tiếng Việt']}**. Chỉ dùng chế độ này cho crop đã xác nhận là biển báo.")
                    st.dataframe(rows, use_container_width=True)
        else:
            scene = recognize_scene(
                rgb,
                classifier=classifier,
                min_confidence=float(options.get("min_confidence", 0.24)),
            )
            hud_img = _draw_hud(rgb, scene["detections"])
            c_left, c_right = st.columns([1.35, 1.0])
            with c_left:
                st.image(
                    hud_img,
                    caption=(
                        f"Ứng viên màu/hình học: {scene['num_candidates']} | "
                        f"Vùng được hiển thị (chưa xác minh): {len(scene['detections'])} | Thời gian: {scene['inference_ms']} ms"
                    ),
                    use_container_width=True,
                )
            with c_right:
                if scene["detections"]:
                    table_rows = []
                    for idx, det in enumerate(scene["detections"], start=1):
                        x1, y1, x2, y2 = det["bbox"]
                        table_rows.append(
                            {
                                "#": idx,
                                "Mã QCVN": det["code"],
                                "Tên Biển báo": det["label"],
                                "Điểm tổng hợp (0–100)": round(det["confidence"] * 100.0, 1),
                                "Điểm màu/biên": round(det.get("material_score", 0.0), 3),
                                "Hình học": det.get("shape_type", ""),
                                "Kích thước (px)": f"{x2-x1}×{y2-y1}",
                            }
                        )
                    st.dataframe(table_rows, use_container_width=True)
                    crop_cols = st.columns(min(4, len(scene["detections"])))
                    for idx, det in enumerate(scene["detections"][:4]):
                        x1, y1, x2, y2 = det["bbox"]
                        crop_cols[idx].image(
                            resize_letterbox(rgb[y1:y2, x1:x2], (96, 96)),
                            caption=f"#{idx+1} {det['code']}\n{det['label'][:22]}",
                            use_container_width=True,
                        )
                else:
                    st.info("Không có vùng vượt ngưỡng đang chọn; điều này không chứng minh ảnh không có biển báo.")

    with tab_stages:
        s1, s2, s3 = st.columns(3)
        s1.image(forensic["stages"]["raw"], caption="1. Ảnh gốc thu nhận", use_container_width=True)
        s2.image(forensic["stages"]["color_calibrated"], caption="2. Chuẩn hóa màu Shades-of-Gray", use_container_width=True)
        s3.image(forensic["stages"]["conditioned"], caption="3. Bilateral + CLAHE LAB + Unsharp", use_container_width=True)

        m_col1, m_col2, m_col3 = st.columns(3)
        mat_heat = (colormaps["turbo"](forensic["surface"]["material_score"])[..., :3] * 255).astype(np.uint8)
        rim_heat = (colormaps["magma"](forensic["surface"]["rim_contrast"])[..., :3] * 255).astype(np.uint8)
        qcvn_rgb = np.stack(
            [
                forensic["surface"]["red_mask"],
                forensic["surface"]["yellow_mask"],
                forensic["surface"]["blue_mask"],
            ],
            axis=-1,
        )
        m_col1.image(mat_heat, caption="4. Điểm heuristic màu/biên (không phải phép đo chất liệu)", use_container_width=True)
        m_col2.image(qcvn_rgb, caption="5. Phân tách Phổ sắc độ QCVN (Đỏ / Vàng / Xanh)", use_container_width=True)
        m_col3.image(rim_heat, caption="6. Năng lượng Biên Bậc thang (Scharr Step-Edge)", use_container_width=True)

    with tab_eval:
        checkpoint = Path(options['model_path'])
        eval_json = checkpoint.parent / 'summary.json'
        if checkpoint.exists() and eval_json.exists():
            data = json.loads(eval_json.read_text(encoding='utf-8'))
            actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if data.get('checkpoint_sha256') == actual_hash:
                st.caption(f'Báo cáo khớp SHA256 checkpoint: {actual_hash}')
                st.write('Phân loại crop từ nhãn thật:')
                st.json(data.get('test_crop_metrics', {}))
                st.write('Đánh giá toàn cảnh riêng:')
                st.json(data.get('test_scene_metrics', {}))
            else:
                st.error('Báo cáo không khớp checkpoint hiện tại; không hiển thị chỉ số.')
        else:
            st.warning('Checkpoint này chưa có báo cáo truy xuất được nguồn theo quy trình mới. Kết quả cũ không được dùng để chứng minh chất lượng lần chạy hiện tại.')


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Hệ thống Giám sát & Nhận dạng Biển báo QCVN", layout="wide")
    st.title("Thực nghiệm nhận diện biển báo giao thông")
    page = st.sidebar.radio('Chức năng', ['Huấn luyện & kết quả', 'Nhận diện'])
    if page == 'Huấn luyện & kết quả':
        from app.training_panel import render_training
        render_training()
        return
    st.warning('Mô hình cổ điển thử nghiệm: có thể nhầm nền và bỏ sót biển nhỏ. Điểm SVM/điểm tổng hợp chưa được hiệu chuẩn xác suất; 50 điểm không có nghĩa 50% khả năng đúng.')
    st.caption('Nhận diện dùng ảnh gốc và tiền xử lý bên trong mô hình cho nhất quán với train. Các tùy chọn ảnh bên dưới chỉ phục vụ xem các bước tiền xử lý. Bản đồ màu/biên không chứng minh vật liệu phản quang.')
    options = render_sidebar(st)
    image = render_upload_section(st)
    if image is not None:
        render_prediction_placeholder(st, image, options)


if __name__ == "__main__":
    main()
