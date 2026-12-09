"""Metrics, latency benchmarking, and experiment exports for P-2.2."""

from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np


YOLO_COLUMNS = {
    "precision": ("metrics/precision(B)", "metrics/precision"),
    "recall": ("metrics/recall(B)", "metrics/recall"),
    "map50": ("metrics/mAP50(B)", "metrics/mAP50"),
    "map50_95": ("metrics/mAP50-95(B)", "metrics/mAP50-95"),
}


def _label_arrays(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if true.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true và y_pred phải là dữ liệu một chiều.")
    if len(true) == 0:
        raise ValueError("Không thể tính metrics trên tập rỗng.")
    if len(true) != len(predicted):
        raise ValueError("y_true và y_pred phải có cùng số phần tử.")
    return true, predicted


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> np.ndarray:
    """Compute rows=true, columns=predicted confusion counts."""
    true, predicted = _label_arrays(y_true, y_pred)
    ordered_labels = (
        list(labels)
        if labels is not None
        else sorted(set(true.tolist()) | set(predicted.tolist()))
    )
    if len(ordered_labels) == 0:
        raise ValueError("Danh sách labels không được rỗng.")
    if len(set(ordered_labels)) != len(ordered_labels):
        raise ValueError("Danh sách labels không được chứa giá trị trùng.")

    index = {label: position for position, label in enumerate(ordered_labels)}
    unknown = (set(true.tolist()) | set(predicted.tolist())) - set(ordered_labels)
    if unknown:
        raise ValueError(f"Labels chưa bao phủ các lớp: {sorted(unknown)}")

    matrix = np.zeros((len(ordered_labels), len(ordered_labels)), dtype=np.int64)
    for actual, prediction in zip(true.tolist(), predicted.tolist(), strict=True):
        matrix[index[actual], index[prediction]] += 1
    return matrix


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    """Compute accuracy and macro/weighted precision, recall, and F1."""
    true, predicted = _label_arrays(y_true, y_pred)
    labels = sorted(set(true.tolist()) | set(predicted.tolist()))
    matrix = compute_confusion_matrix(true, predicted, labels)
    support = matrix.sum(axis=1).astype(float)
    predicted_count = matrix.sum(axis=0).astype(float)
    true_positive = np.diag(matrix).astype(float)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    weights = support / support.sum()

    return {
        "accuracy": float(true_positive.sum() / matrix.sum()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "precision_weighted": float(np.sum(precision * weights)),
        "recall_weighted": float(np.sum(recall * weights)),
        "f1_weighted": float(np.sum(f1 * weights)),
    }


def _flatten_mapping(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            flattened.update(_flatten_mapping(item, full_key))
        else:
            flattened[full_key] = item
    return flattened


def export_comparison_table(
    results: Sequence[dict[str, Any]],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Flatten experiment records and optionally export CSV or Markdown."""
    rows = [_flatten_mapping(dict(result)) for result in results]
    if not rows:
        raise ValueError("Cần ít nhất một kết quả thí nghiệm.")
    if output_path is None:
        return rows

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))

    if destination.suffix.lower() == ".csv":
        with destination.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    elif destination.suffix.lower() in {".md", ".markdown"}:
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join("---" for _ in columns) + " |"
        body = [
            "| " + " | ".join(str(row.get(column, "")) for column in columns) + " |"
            for row in rows
        ]
        destination.write_text(
            "\n".join([header, separator, *body]) + "\n", encoding="utf-8"
        )
    else:
        raise ValueError("Bảng so sánh chỉ hỗ trợ định dạng .csv hoặc .md.")
    return rows


def _float_value(row: dict[str, str], candidates: Sequence[str]) -> float:
    stripped = {key.strip(): value.strip() for key, value in row.items()}
    for candidate in candidates:
        if candidate in stripped and stripped[candidate] != "":
            return float(stripped[candidate])
    raise ValueError("Không tìm thấy cột YOLO: " + " hoặc ".join(candidates))


def load_yolo_epoch_metrics(results_csv: str | Path) -> list[dict[str, float]]:
    """Load per-epoch detection metrics from Ultralytics results.csv."""
    source = Path(results_csv).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy results.csv: {source}")

    records: list[dict[str, float]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for position, row in enumerate(reader):
            epoch_text = next(
                (value for key, value in row.items() if key.strip() == "epoch"),
                str(position),
            )
            record = {"epoch": float(epoch_text.strip())}
            for metric, candidates in YOLO_COLUMNS.items():
                record[metric] = _float_value(row, candidates)
            records.append(record)

    if not records:
        raise ValueError(f"results.csv không có epoch nào: {source}")
    return records


def select_best_yolo_epoch(records: Sequence[dict[str, float]]) -> dict[str, float]:
    """Select the epoch with highest mAP50-95, then mAP50 as tie-breaker."""
    if not records:
        raise ValueError("Không có kết quả YOLO để lựa chọn.")
    return dict(max(records, key=lambda row: (row["map50_95"], row["map50"])))


def summarize_latency(latency_ms: Sequence[float]) -> dict[str, float]:
    """Summarize measured end-to-end inference latency and derived FPS."""
    values = np.asarray(latency_ms, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("latency_ms phải là danh sách một chiều không rỗng.")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Mọi giá trị latency phải hữu hạn và lớn hơn 0.")

    mean = float(values.mean())
    return {
        "samples": float(len(values)),
        "latency_mean_ms": mean,
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.percentile(values, 95)),
        "latency_min_ms": float(values.min()),
        "latency_max_ms": float(values.max()),
        "fps": 1000.0 / mean,
    }


def benchmark_callable(
    predict: Callable[[Any], Any],
    sample: Any,
    warmup: int = 10,
    iterations: int = 100,
    synchronize: Callable[[], None] | None = None,
) -> tuple[list[float], dict[str, float]]:
    """Benchmark one callable; GPU callers should provide a synchronize callback."""
    if warmup < 0 or iterations <= 0:
        raise ValueError("warmup phải >= 0 và iterations phải > 0.")

    for _ in range(warmup):
        predict(sample)
    if synchronize is not None:
        synchronize()

    latency_ms: list[float] = []
    for _ in range(iterations):
        if synchronize is not None:
            synchronize()
        started = perf_counter()
        predict(sample)
        if synchronize is not None:
            synchronize()
        latency_ms.append((perf_counter() - started) * 1000.0)
    return latency_ms, summarize_latency(latency_ms)


def build_detection_report(
    experiment_name: str,
    results_csv: str | Path,
    latency_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Combine best validation metrics and optional latency into one record."""
    epochs = load_yolo_epoch_metrics(results_csv)
    report: dict[str, Any] = {
        "experiment": experiment_name,
        "detection": select_best_yolo_epoch(epochs),
        "epochs_recorded": len(epochs),
    }
    if latency_ms is not None:
        report["performance"] = summarize_latency(latency_ms)
    return report


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    return float(inter / max(1e-9, area_a + area_b - inter))


def evaluate_proposals_by_size(
    proposals_per_image: Sequence[Sequence[dict[str, Any]]],
    truth_per_image: Sequence[Sequence[dict[str, Any]]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Measure class-agnostic proposal recall broken down by GT bounding-box pixel area.

    Buckets follow COCO area thresholds:
    - small: area < 32*32 (1024 px^2)
    - medium: 32*32 <= area < 96*96 (9216 px^2)
    - large: area >= 96*96
    """
    if len(proposals_per_image) != len(truth_per_image):
        raise ValueError("proposals_per_image and truth_per_image must have equal length")

    buckets = {
        "small_lt_32px": {"matched": 0, "total": 0},
        "medium_32_96px": {"matched": 0, "total": 0},
        "large_ge_96px": {"matched": 0, "total": 0},
    }
    total_proposals = 0

    for props, truth in zip(proposals_per_image, truth_per_image):
        total_proposals += len(props)
        prop_boxes = [p["bbox"] for p in props]
        for gt in truth:
            gb = gt["bbox"]
            area = max(0.0, float(gb[2]) - float(gb[0])) * max(0.0, float(gb[3]) - float(gb[1]))
            if area < 1024.0:
                key = "small_lt_32px"
            elif area < 9216.0:
                key = "medium_32_96px"
            else:
                key = "large_ge_96px"
            buckets[key]["total"] += 1
            best_iou = max((box_iou(pb, gb) for pb in prop_boxes), default=0.0)
            if best_iou >= iou_threshold:
                buckets[key]["matched"] += 1

    total_gt = sum(v["total"] for v in buckets.values())
    total_matched = sum(v["matched"] for v in buckets.values())
    out: dict[str, Any] = {
        "iou_threshold": float(iou_threshold),
        "images": len(truth_per_image),
        "avg_proposals_per_image": round(total_proposals / max(1, len(truth_per_image)), 2),
        "overall_recall": round(total_matched / max(1, total_gt), 4),
        "matched": total_matched,
        "total_gt": total_gt,
        "by_size": {},
    }
    for key, counts in buckets.items():
        out["by_size"][key] = {
            "matched": counts["matched"],
            "total": counts["total"],
            "recall": round(counts["matched"] / max(1, counts["total"]), 4) if counts["total"] > 0 else None,
        }
    return out


def _voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute VOC all-point interpolated Average Precision."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_map(
    predictions_per_image: Sequence[Sequence[dict[str, Any]]],
    truth_per_image: Sequence[Sequence[dict[str, Any]]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute VOC all-point interpolated mAP@IoU across all GT-present classes."""
    if len(predictions_per_image) != len(truth_per_image):
        raise ValueError("predictions_per_image and truth_per_image must have equal length")

    gt_by_class_img: dict[int, dict[int, list[dict[str, Any]]]] = {}
    preds_by_class: dict[int, list[tuple[float, int, Sequence[float]]]] = {}
    gt_counts: dict[int, int] = {}

    for img_idx, (preds, truth) in enumerate(zip(predictions_per_image, truth_per_image)):
        for gt in truth:
            cid = int(gt["class_id"])
            gt_counts[cid] = gt_counts.get(cid, 0) + 1
            gt_by_class_img.setdefault(cid, {}).setdefault(img_idx, []).append(
                {"bbox": gt["bbox"], "used": False}
            )
        for pred in preds:
            cid = int(pred["class_id"])
            preds_by_class.setdefault(cid, []).append(
                (float(pred.get("confidence", 0.0)), img_idx, pred["bbox"])
            )

    ap_per_class: dict[int, float] = {}
    for cid, n_gt in sorted(gt_counts.items()):
        class_preds = sorted(preds_by_class.get(cid, []), key=lambda x: x[0], reverse=True)
        if not class_preds:
            ap_per_class[cid] = 0.0
            continue
        tp = np.zeros(len(class_preds), dtype=np.float64)
        fp = np.zeros(len(class_preds), dtype=np.float64)
        class_gts = gt_by_class_img.get(cid, {})
        for p_idx, (_, img_idx, p_box) in enumerate(class_preds):
            candidates = class_gts.get(img_idx, [])
            best_iou = 0.0
            best_j = -1
            for j, gt_item in enumerate(candidates):
                if gt_item["used"]:
                    continue
                ov = box_iou(p_box, gt_item["bbox"])
                if ov > best_iou:
                    best_iou = ov
                    best_j = j
            if best_iou >= iou_threshold and best_j >= 0:
                candidates[best_j]["used"] = True
                tp[p_idx] = 1.0
            else:
                fp[p_idx] = 1.0
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(1, n_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap_per_class[cid] = _voc_ap(recalls, precisions)

    mean_ap = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return {
        "protocol": "VOC_all_point_interpolated_AP",
        "iou_threshold": float(iou_threshold),
        "classes_evaluated": len(ap_per_class),
        "map": round(mean_ap, 4),
        "ap_per_class": {str(k): round(v, 4) for k, v in ap_per_class.items()},
    }
    if latency_ms is not None:
        report["performance"] = summarize_latency(latency_ms)
    return report
