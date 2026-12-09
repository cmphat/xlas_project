"""Quantitative evaluation, ablation study, confusion matrix & error analysis for dev-minh."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.classical import ClassicalTrafficSignClassifier
from scripts.train_classical import load_metadata, read_crops
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_per_class_report,
    export_comparison_table,
    find_top_confused_pairs,
)
from src.preprocessing.pipeline import resize_letterbox
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _evaluate_split(
    classifier: ClassicalTrafficSignClassifier,
    crops: list[np.ndarray],
    labels: list[int],
) -> tuple[dict[str, float], dict]:
    t0 = time.perf_counter()
    pred = classifier.predict(crops, top_k=5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    probs = pred.get("probabilities")
    model_classes = classifier.model.steps[-1][1].classes_ if hasattr(classifier.model, "steps") else None
    metrics = compute_classification_metrics(labels, pred["labels"], probabilities=probs, classes=model_classes)
    metrics["num_samples"] = len(labels)
    metrics["total_ms"] = round(elapsed_ms, 2)
    metrics["ms_per_crop"] = round(elapsed_ms / max(1, len(labels)), 3)
    metrics["throughput_crops_per_sec"] = round(1000.0 / max(1e-3, metrics["ms_per_crop"]), 1)
    return metrics, pred


def _plot_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_codes: list[str],
    out_path: Path,
) -> None:
    present = sorted(set(y_true) | set(y_pred))
    cm = compute_confusion_matrix(y_true, y_pred, labels=present)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float32) / row_sums
    tick_labels = [class_codes[i] if i < len(class_codes) else str(i) for i in present]

    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        cm_norm,
        cmap="YlOrRd",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Tỉ lệ dự đoán theo hàng (Normalized Recall)"},
        ax=ax,
    )
    ax.set_title("Ma trận Nhầm lẫn Chuẩn hóa trên Tập Kiểm thử Độc lập (Test Set)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Mã Biển báo Dự đoán (Predicted QCVN Code)", fontsize=11)
    ax.set_ylabel("Mã Biển báo Thực tế (Ground-Truth QCVN Code)", fontsize=11)
    plt.xticks(rotation=75, fontsize=7.5)
    plt.yticks(rotation=0, fontsize=7.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_top_confused(confused_pairs: list[dict], out_path: Path) -> None:
    if not confused_pairs:
        return
    top = confused_pairs[:10][::-1]
    labels = [f"{p['true_code']} ({p['true_name'][:20]}) -> {p['pred_code']} ({p['pred_name'][:20]})" for p in top]
    counts = [p["count"] for p in top]

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.barh(labels, counts, color="#c0392b", edgecolor="#1c2833")
    for bar, p in zip(bars, top):
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{p['count']} ca ({p['confusion_rate']*100:.1f}%)",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Top 10 Cặp Biển báo Dễ Nhầm lẫn Nhất trên Tập Test", fontsize=13, fontweight="bold")
    ax.set_xlabel("Số ca nhầm lẫn")
    ax.set_xlim(0, max(counts) * 1.25 + 1)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_error_cases(
    crops: list[np.ndarray],
    meta: list[dict],
    y_true: list[int],
    pred: dict,
    classifier: ClassicalTrafficSignClassifier,
    out_path: Path,
) -> None:
    y_pred = [int(x) for x in pred["labels"]]
    confs = [float(x) for x in pred["confidence"]]

    correct_small = [
        idx
        for idx in range(len(crops))
        if y_true[idx] == y_pred[idx] and max(meta[idx]["width_px"], meta[idx]["height_px"]) <= 34
    ]
    correct_high = [idx for idx in range(len(crops)) if y_true[idx] == y_pred[idx]]
    chosen_ok: list[int] = []
    seen_ok_cls: set[int] = set()
    for idx in correct_small + correct_high:
        if y_true[idx] not in seen_ok_cls:
            chosen_ok.append(idx)
            seen_ok_cls.add(y_true[idx])
        if len(chosen_ok) == 4:
            break

    wrong = [idx for idx in range(len(crops)) if y_true[idx] != y_pred[idx]]
    wrong.sort(key=lambda i: confs[i], reverse=True)
    chosen_err = wrong[:4]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
    fig.suptitle(
        "Phân tích Định tính: Các ca Nhận diện Đúng (Tầm xa/Nhỏ) & Các ca Nhận nhầm Điển hình",
        fontsize=13.5,
        fontweight="bold",
    )

    for col in range(4):
        ax_ok = axes[0, col]
        if col < len(chosen_ok):
            idx = chosen_ok[col]
            disp = resize_letterbox(crops[idx], (96, 96))
            ax_ok.imshow(disp)
            t_code = classifier.get_class_code(y_true[idx])
            t_name = classifier.get_class_name(y_true[idx])[:26]
            sz = f"{meta[idx]['width_px']}x{meta[idx]['height_px']}px"
            ax_ok.set_title(
                f"ĐÚNG | {t_code} ({sz})\n{t_name}\nConf: {confs[idx]*100:.1f}%",
                fontsize=8.8,
                color="#1e8449",
                fontweight="bold",
            )
        ax_ok.axis("off")

        ax_err = axes[1, col]
        if col < len(chosen_err):
            idx = chosen_err[col]
            disp = resize_letterbox(crops[idx], (96, 96))
            ax_err.imshow(disp)
            t_code = classifier.get_class_code(y_true[idx])
            p_code = classifier.get_class_code(y_pred[idx])
            p_name = classifier.get_class_name(y_pred[idx])[:24]
            sz = f"{meta[idx]['width_px']}x{meta[idx]['height_px']}px"
            reason = "Độ phân giải thấp/xa" if max(meta[idx]["width_px"], meta[idx]["height_px"]) < 26 else "Hình thái viền tương đồng"
            ax_err.set_title(
                f"NHẦM ({sz}) | Thật: {t_code}\nĐoán: {p_code} ({p_name})\nLý do: {reason}",
                fontsize=8.5,
                color="#c0392b",
                fontweight="bold",
            )
        ax_err.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/archive/archive")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split-dir", default="outputs/metrics/split_70_15_15")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/classical_svm.pkl")
    parser.add_argument("--metrics-dir", default="outputs/metrics")
    parser.add_argument("--figures-dir", default="outputs/figures")
    args = parser.parse_args()

    dataset = Path(args.dataset_dir)
    split_dir = Path(args.split_dir)
    metrics_dir = Path(args.metrics_dir)
    figures_dir = Path(args.figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cfg, class_names, class_codes = load_metadata(dataset, Path(args.config))

    with Path(args.checkpoint).open("rb") as handle:
        classifier: ClassicalTrafficSignClassifier = pickle.load(handle)

    train_files = (split_dir / "train_files.txt").read_text(encoding="utf-8").split()
    val_files = (split_dir / "val_files.txt").read_text(encoding="utf-8").split()
    test_files = (split_dir / "test_files.txt").read_text(encoding="utf-8").split()

    train_crops, train_labels, _ = read_crops(dataset, train_files)
    val_crops, val_labels, _ = read_crops(dataset, val_files)
    test_crops, test_labels, test_meta = read_crops(dataset, test_files)

    val_metrics, _ = _evaluate_split(classifier, val_crops, val_labels)
    test_metrics, test_pred = _evaluate_split(classifier, test_crops, test_labels)

    # Ablation baseline: Naive uncalibrated single-scale HOG + global HSV without spatial rings/LAB
    naive_cfg = {
        "training": {
            "classical": {
                "hog_orientations": 9,
                "hog_pixels_per_cell": [8, 8],
                "hog_cells_per_block": [2, 2],
                "use_fine_center_hog": False,
                "hsv_bins": [8, 8, 8],
                "use_spatial_rings": False,
                "use_lab_chroma": False,
                "condition_crop": False,
                "svm_kernel": "rbf",
                "svm_c": 1.0,
            }
        }
    }
    naive_clf = ClassicalTrafficSignClassifier(config=naive_cfg, class_names=class_names, class_codes=class_codes)
    naive_clf.train(train_crops, train_labels)
    naive_test_metrics, _ = _evaluate_split(naive_clf, test_crops, test_labels)

    comparison_rows = [
        {
            "pipeline_variant": "Baseline cũ (Raw Stretch + Global HOG + Global HSV + SVM C=1)",
            "accuracy": round(naive_test_metrics["accuracy"], 4),
            "precision_macro": round(naive_test_metrics["precision_macro"], 4),
            "recall_macro": round(naive_test_metrics["recall_macro"], 4),
            "f1_macro": round(naive_test_metrics["f1_macro"], 4),
            "f1_weighted": round(naive_test_metrics["f1_weighted"], 4),
            "top_3_accuracy": round(naive_test_metrics.get("top_3_accuracy", 0.0), 4),
            "ms_per_crop": naive_test_metrics["ms_per_crop"],
        },
        {
            "pipeline_variant": "Nâng cấp (Color Constancy + CLAHE LAB + Letterbox + Multi-HOG + Concentric HSV/LAB + SVM C=8)",
            "accuracy": round(test_metrics["accuracy"], 4),
            "precision_macro": round(test_metrics["precision_macro"], 4),
            "recall_macro": round(test_metrics["recall_macro"], 4),
            "f1_macro": round(test_metrics["f1_macro"], 4),
            "f1_weighted": round(test_metrics["f1_weighted"], 4),
            "top_3_accuracy": round(test_metrics.get("top_3_accuracy", 0.0), 4),
            "ms_per_crop": test_metrics["ms_per_crop"],
        },
    ]
    export_comparison_table(comparison_rows, str(metrics_dir / "classical_ablation_comparison.csv"))
    export_comparison_table(comparison_rows, str(metrics_dir / "classical_ablation_comparison.md"))

    per_class_df = compute_per_class_report(
        test_labels, test_pred["labels"], class_names=class_names, class_codes=class_codes
    )
    per_class_df.to_csv(metrics_dir / "classical_per_class_report.csv", index=False, encoding="utf-8-sig")

    confused_pairs = find_top_confused_pairs(
        test_labels, test_pred["labels"], class_names=class_names, class_codes=class_codes, top_n=15
    )

    _plot_confusion_matrix(test_labels, list(test_pred["labels"]), class_codes, figures_dir / "classical_confusion_matrix.png")
    _plot_top_confused(confused_pairs, figures_dir / "top_confused_pairs.png")
    _plot_error_cases(test_crops, test_meta, test_labels, test_pred, classifier, figures_dir / "error_analysis_cases.png")

    summary = {
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "naive_baseline_test_metrics": naive_test_metrics,
        "improvement_over_naive": {
            "accuracy_gain_pct": round((test_metrics["accuracy"] - naive_test_metrics["accuracy"]) * 100.0, 2),
            "f1_macro_gain_pct": round((test_metrics["f1_macro"] - naive_test_metrics["f1_macro"]) * 100.0, 2),
            "f1_weighted_gain_pct": round((test_metrics["f1_weighted"] - naive_test_metrics["f1_weighted"]) * 100.0, 2),
        },
        "top_confused_pairs": confused_pairs[:10],
    }
    (metrics_dir / "classical_evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["test_metrics"], ensure_ascii=False, indent=2))
    print("Improvement vs naive:", json.dumps(summary["improvement_over_naive"], ensure_ascii=False))


if __name__ == "__main__":
    main()
