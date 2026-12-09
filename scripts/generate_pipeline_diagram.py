"""Generate a 300-DPI System Architecture & Signal-Processing Pipeline Diagram (Criterion 1.1 & 3.3)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def generate_diagram(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(18, 8.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 8.5)
    ax.axis("off")

    ax.text(
        9.0,
        8.05,
        "SƠ ĐỒ KIẾN TRÚC TỔNG THỂ HỆ THỐNG GIÁM SÁT & NHẬN DẠNG BIỂN BÁO GIAO THÔNG VIỆT NAM (QCVN 41:2019)",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1b2631",
    )

    boxes = [
        (0.4, 4.7, 2.9, 2.5, "#1f618d", "1. THU NHẬN TÍN HIỆU\n(Input Acquisition)",
         "• Camera An ninh / Mobile LAN\n• Stream SD/HD/FullHD JPEG\n• Upload ảnh gốc bảo toàn DPI\n• Kiểm soát Backpressure"),
        (3.8, 4.7, 3.2, 2.5, "#117864", "2. CHUẨN HÓA MÀU & ĐỘ NÉT\n(Photometric Conditioning)",
         "• Cân bằng trắng Shades-of-Gray\n• Khử nhiễu Bilateral giữ cạnh\n• Cân bằng CLAHE trên kênh L*\n• Unsharp Masking nét chữ số"),
        (7.5, 4.7, 3.3, 2.5, "#b9770e", "3. PHÂN BIỆT CHẤT LIỆU & HÌNH HỌC\n(Material & Geometry Proposal)",
         "• Sắc độ màng phản quang LAB+HSV\n• Độ phẳng bề mặt vs tán cây/vải\n• Tái tạo viền rỗng + Độ tròn/Đa giác\n• Lọc trùng lặp IoU NMS"),
        (11.3, 4.7, 3.2, 2.5, "#884ea0", "4. TRÍCH ĐẶC TRƯNG ĐA TỈ LỆ\n(Multi-Descriptor Extraction)",
         "• Letterbox 64x64 chống biến dạng\n• SIMD HOG toàn cục + HOG tâm 4x4\n• Phổ màu Đồng tâm (Tâm / Viền)\n• Loại bỏ 4 góc nhiễu nền đường"),
        (15.0, 4.7, 2.6, 2.5, "#c0392b", "5. ĐỊNH DANH & HIỂN THỊ\n(Classification & HUD)",
         "• StandardScaler + RBF-SVM\n• Top-K xác suất 52 lớp QCVN\n• HUD Bounding Box thời gian thực\n• Giám định ảnh trung gian"),
    ]

    for x, y, w, h, color, title, body in boxes:
        card = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            linewidth=2.0, edgecolor=color, facecolor="#fdfefe"
        )
        header = mpatches.FancyBboxPatch(
            (x, y + h - 0.72), w, 0.72, boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=0, facecolor=color
        )
        ax.add_patch(card)
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax.text(x + 0.14, y + h - 0.92, body, ha="left", va="top", color="#1c2833", fontsize=8.6, linespacing=1.42)

    arrow_xs = [(3.35, 3.75), (7.05, 7.45), (10.85, 11.25), (14.55, 14.95)]
    for x1, x2 in arrow_xs:
        ax.annotate(
            "", xy=(x2, 5.95), xytext=(x1, 5.95),
            arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.35", lw=2.4, color="#2c3e50")
        )

    bottom_boxes = [
        (0.8, 0.9, 5.1, 2.7, "#2e4053", "QUẢN TRỊ DỮ LIỆU CHỐNG RÒ RỈ (Criterion 2.1)",
         "• Kiểm toán 3.216 ảnh / 8.334 biển báo / 52 lớp QCVN 41:2019\n"
         "• Phát hiện chuỗi khung hình video liên tiếp (Sequence Grouping)\n"
         "• Chia Group-Stratified 70% Train / 15% Val / 15% Test (0% trùng clip)\n"
         "• Quy tắc an toàn: CẤM lật ngang (horizontal_flip=False)"),
        (6.45, 0.9, 5.1, 2.7, "#2e4053", "ĐỐI CHỨNG KHOA HỌC & ABLATION (Criteria 2.3 & 2.4)",
         "• Đối chứng Raw HOG+HSV vs Chuẩn màu + Multi-HOG + Đồng tâm LAB\n"
         "• Đo Accuracy, Macro/Weighted Precision, Recall, F1, Top-3 Acc\n"
         "• Phân tích Ma trận nhầm lẫn & Top cặp biển báo dễ nhầm\n"
         "• Sẵn sàng đối chứng trực tiếp với nhánh Deep Learning (CNN/MobileNet)"),
        (12.1, 0.9, 5.1, 2.7, "#2e4053", "VẬN HÀNH GIÁM SÁT THỜI GIAN THỰC (Criterion 1.5)",
         "• Trung tâm Giám định Streamlit: Upload FullHD + Bảng đo chất lượng ảnh\n"
         "• Server FastAPI + WebSocket (/live): Kết nối Camera điện thoại qua LAN\n"
         "• Nạp sẵn mô hình trong RAM: Độ trễ phân loại ~1-3 ms / vùng biển báo\n"
         "• Hiển thị đồng thời độ nét Laplacian, độ lệch màu & xác suất Top-K"),
    ]

    for x, y, w, h, color, title, body in bottom_boxes:
        card = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.16",
            linewidth=1.8, edgecolor=color, facecolor="#f4f6f7"
        )
        ax.add_patch(card)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", color=color, fontsize=9.3, fontweight="bold")
        ax.text(x + 0.16, y + h - 0.68, body, ha="left", va="top", color="#1c2833", fontsize=8.5, linespacing=1.42)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(output_path)


if __name__ == "__main__":
    generate_diagram(Path("outputs/figures/system_pipeline_diagram.png"))
