"""Comprehensive forensic dataset audit for Vietnamese Traffic Sign Surveillance.

Audits:
- Image integrity, resolutions, aspect ratios, and empty/unlabeled frames.
- Object bounding-box scale distribution (COCO small <32px, medium 32-96px, large >=96px).
- Spatial density heatmap of sign locations across camera field-of-view.
- Video-sequence continuity detection to expose frame-level data leakage risks.
- Exports manifest CSV, summary JSON, Vietnamese/QCVN class mapping, and 300-DPI figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_dataset(dataset_dir: Path, output_dir: Path, figures_dir: Path | None = None) -> dict:
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    split_dir = dataset_dir / "split_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)

    class_names = _read_lines(dataset_dir / "classes_vie.txt")
    class_codes = _read_lines(dataset_dir / "classes.txt")
    class_names_en = _read_lines(dataset_dir / "classes_en.txt")

    image_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    orig_train = set((split_dir / "train_files.txt").read_text(encoding="utf-8").split()) if (split_dir / "train_files.txt").exists() else set()
    orig_test = set((split_dir / "test_files.txt").read_text(encoding="utf-8").split()) if (split_dir / "test_files.txt").exists() else set()

    rows: list[dict] = []
    class_counts: Counter[int] = Counter()
    size_counts: Counter[str] = Counter()
    scale_buckets: Counter[str] = Counter()
    box_widths_px: list[float] = []
    box_heights_px: list[float] = []
    centers_xy: list[tuple[float, float]] = []

    # Sequence continuity tracking (resolution + consecutive stem + overlapping sign classes)
    seq_id = 0
    prev_size: tuple[int, int] | None = None
    prev_classes: set[int] | None = None
    prev_num: int | None = None
    seq_frame_counts: Counter[int] = Counter()

    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        labels: list[int] = []
        valid = True

        try:
            with Image.open(image_path) as image:
                width, height = image.size
                size_counts[f"{width}x{height}"] += 1
        except Exception:
            width = height = 0
            valid = False

        if label_path.exists() and width > 0 and height > 0:
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    valid = False
                    continue
                try:
                    class_id = int(parts[0])
                    xc, yc, bw, bh = [float(x) for x in parts[1:]]
                    coords_ok = all(0.0 <= x <= 1.0 for x in (xc, yc, bw, bh)) and bw > 0 and bh > 0
                    valid = valid and coords_ok and (0 <= class_id < len(class_names))
                    if coords_ok and 0 <= class_id < len(class_names):
                        labels.append(class_id)
                        class_counts[class_id] += 1
                        w_px = bw * width
                        h_px = bh * height
                        area_px = w_px * h_px
                        box_widths_px.append(w_px)
                        box_heights_px.append(h_px)
                        centers_xy.append((xc, yc))
                        if area_px < 32 * 32:
                            scale_buckets["small_lt_32px"] += 1
                        elif area_px < 96 * 96:
                            scale_buckets["medium_32_96px"] += 1
                        else:
                            scale_buckets["large_ge_96px"] += 1
                except ValueError:
                    valid = False
        else:
            valid = False

        cur_classes = set(labels)
        stem_num = int(image_path.stem) if image_path.stem.isdigit() else None
        if prev_size is not None:
            is_consecutive = (stem_num is not None and prev_num is not None and (stem_num - prev_num) == 1)
            same_res = (width, height) == prev_size
            class_continuity = bool(cur_classes & (prev_classes or set())) or (not cur_classes and not prev_classes)
            if not (is_consecutive and same_res and class_continuity and seq_frame_counts[seq_id] < 12):
                seq_id += 1
        seq_frame_counts[seq_id] += 1
        prev_size = (width, height)
        prev_classes = cur_classes
        prev_num = stem_num

        orig_split = "train" if image_path.name in orig_train else "test" if image_path.name in orig_test else "unassigned"
        rows.append(
            {
                "file": image_path.name,
                "sequence_id": seq_id,
                "width": width,
                "height": height,
                "orig_split": orig_split,
                "num_objects": len(labels),
                "class_ids": ",".join(map(str, sorted(cur_classes))),
                "valid": valid,
            }
        )

    with (output_dir / "dataset_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    class_table = []
    for idx, name_vi in enumerate(class_names):
        code = class_codes[idx] if idx < len(class_codes) else f"CLS_{idx:02d}"
        name_en = class_names_en[idx] if idx < len(class_names_en) else ""
        class_table.append(
            {
                "class_id": idx,
                "qcvn_code": code,
                "name_vi": name_vi,
                "name_en": name_en,
                "object_count": class_counts.get(idx, 0),
            }
        )
    with (output_dir / "class_catalog.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_id", "qcvn_code", "name_vi", "name_en", "object_count"])
        writer.writeheader()
        writer.writerows(class_table)

    summary = {
        "images": len(image_paths),
        "labeled_images": sum(row["num_objects"] > 0 for row in rows),
        "empty_or_unassigned_images": sum(row["num_objects"] == 0 for row in rows),
        "objects": sum(row["num_objects"] for row in rows),
        "classes": len(class_names),
        "video_sequences_detected": len(seq_frame_counts),
        "avg_frames_per_sequence": round(float(np.mean(list(seq_frame_counts.values()))), 2),
        "class_codes": class_codes,
        "class_names": class_names,
        "split_images": {
            "train": len(orig_train),
            "test": len(orig_test),
            "unassigned": len(set(row["file"] for row in rows) - orig_train - orig_test),
        },
        "image_sizes": dict(size_counts),
        "bbox_scale_distribution": dict(scale_buckets),
        "bbox_pixel_stats": {
            "median_width_px": round(float(np.median(box_widths_px)), 1) if box_widths_px else 0.0,
            "median_height_px": round(float(np.median(box_heights_px)), 1) if box_heights_px else 0.0,
            "min_side_px": round(float(min(min(box_widths_px), min(box_heights_px))), 1) if box_widths_px else 0.0,
            "p90_side_px": round(float(np.percentile(box_widths_px, 90)), 1) if box_widths_px else 0.0,
        },
        "objects_per_class": {str(k): v for k, v in sorted(class_counts.items())},
        "invalid_label_or_image_rows": sum(not row["valid"] for row in rows),
    }

    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "class_names_vie.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")

    # High-resolution forensic dataset report figure (3 panels)
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.22)

    ax_bar = fig.add_subplot(gs[0, :])
    ids = list(range(len(class_names)))
    values = [class_counts.get(cid, 0) for cid in ids]
    labels_short = [class_codes[cid] if cid < len(class_codes) else str(cid) for cid in ids]
    colors = ["#c0392b" if v >= 300 else "#2980b9" if v >= 50 else "#e67e22" for v in values]
    ax_bar.bar(ids, values, color=colors, edgecolor="#1c2833", linewidth=0.5)
    ax_bar.set_title("Phân bố 8.334 mẫu Biển báo Giao thông Việt Nam trên 52 lớp (Mã QCVN 41:2019)", fontsize=13, fontweight="bold")
    ax_bar.set_ylabel("Số lượng mẫu (Objects)", fontsize=11)
    ax_bar.set_xticks(ids)
    ax_bar.set_xticklabels(labels_short, rotation=65, ha="right", fontsize=8)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

    ax_scale = fig.add_subplot(gs[1, 0])
    scale_labels = [
        f"Nhỏ (<32x32 px)\n[{scale_buckets['small_lt_32px']}]",
        f"Trung bình (32-96 px)\n[{scale_buckets['medium_32_96px']}]",
        f"Lớn (>=96x96 px)\n[{scale_buckets['large_ge_96px']}]",
    ]
    scale_vals = [
        scale_buckets["small_lt_32px"],
        scale_buckets["medium_32_96px"],
        scale_buckets["large_ge_96px"],
    ]
    bars = ax_scale.bar(scale_labels, scale_vals, color=["#e74c3c", "#f39c12", "#27ae60"], width=0.55, edgecolor="#1c2833")
    for bar, val in zip(bars, scale_vals):
        pct = 100.0 * val / max(1, sum(scale_vals))
        ax_scale.text(bar.get_x() + bar.get_width() / 2, val + 60, f"{pct:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax_scale.set_title("Phân bố Độ phân giải Vùng biển báo (Thách thức Camera tầm xa)", fontsize=11.5, fontweight="bold")
    ax_scale.set_ylabel("Số lượng đối tượng")
    ax_scale.set_ylim(0, max(scale_vals) * 1.18)
    ax_scale.grid(axis="y", linestyle="--", alpha=0.35)

    ax_heat = fig.add_subplot(gs[1, 1])
    if centers_xy:
        xs = [pt[0] for pt in centers_xy]
        ys = [pt[1] for pt in centers_xy]
        heat, _, _ = np.histogram2d(ys, xs, bins=[24, 36], range=[[0, 1], [0, 1]])
        im_plot = ax_heat.imshow(heat, origin="upper", extent=[0, 1, 1, 0], aspect="auto", cmap="inferno")
        fig.colorbar(im_plot, ax=ax_heat, fraction=0.046, pad=0.04, label="Mật độ xuất hiện")
    ax_heat.set_title("Bản đồ Nhiệt Vị trí Biển báo trên Khung hình Camera Giám sát", fontsize=11.5, fontweight="bold")
    ax_heat.set_xlabel("Tọa độ ngang chuẩn hóa (X)")
    ax_heat.set_ylabel("Tọa độ dọc chuẩn hóa (Y)")

    dist_path = output_dir / "dataset_distribution.png"
    fig.savefig(dist_path, dpi=300, bbox_inches="tight")
    if figures_dir is not None:
        fig.savefig(figures_dir / "dataset_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/archive/archive")
    parser.add_argument("--output-dir", default="outputs/metrics/dataset_audit")
    parser.add_argument("--figures-dir", default="outputs/figures")
    args = parser.parse_args()
    summary = audit_dataset(Path(args.dataset_dir), Path(args.output_dir), Path(args.figures_dir))
    printable = {k: v for k, v in summary.items() if k not in {"class_names", "class_codes", "objects_per_class"}}
    print(json.dumps(printable, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
