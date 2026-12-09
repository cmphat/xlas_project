import csv
from pathlib import Path

import pytest

from src.evaluation.detection_metrics import (
    build_detection_report,
    compute_classification_metrics,
    compute_confusion_matrix,
    export_comparison_table,
    load_yolo_epoch_metrics,
    select_best_yolo_epoch,
    summarize_latency,
)


def test_classification_metrics_and_confusion_matrix() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    metrics = compute_classification_metrics(y_true, y_pred)
    matrix = compute_confusion_matrix(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert matrix.tolist() == [[1, 1], [0, 2]]


def _write_results_csv(path: Path) -> None:
    columns = [
        "epoch",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            [
                {
                    "epoch": 0,
                    "metrics/precision(B)": 0.70,
                    "metrics/recall(B)": 0.60,
                    "metrics/mAP50(B)": 0.65,
                    "metrics/mAP50-95(B)": 0.40,
                },
                {
                    "epoch": 1,
                    "metrics/precision(B)": 0.80,
                    "metrics/recall(B)": 0.75,
                    "metrics/mAP50(B)": 0.78,
                    "metrics/mAP50-95(B)": 0.55,
                },
            ]
        )


def test_load_and_select_best_yolo_epoch(tmp_path: Path) -> None:
    results_csv = tmp_path / "results.csv"
    _write_results_csv(results_csv)

    records = load_yolo_epoch_metrics(results_csv)
    best = select_best_yolo_epoch(records)

    assert len(records) == 2
    assert best["epoch"] == 1
    assert best["map50_95"] == pytest.approx(0.55)


def test_latency_summary_uses_mean_and_p95() -> None:
    summary = summarize_latency([10, 20, 30, 40, 50])

    assert summary["latency_mean_ms"] == pytest.approx(30)
    assert summary["latency_p95_ms"] == pytest.approx(48)
    assert summary["fps"] == pytest.approx(1000 / 30)


def test_build_and_export_detection_report(tmp_path: Path) -> None:
    results_csv = tmp_path / "results.csv"
    output_csv = tmp_path / "comparison.csv"
    _write_results_csv(results_csv)

    report = build_detection_report("baseline", results_csv, [10, 12, 14])
    rows = export_comparison_table([report], output_csv)

    assert report["detection"]["map50"] == pytest.approx(0.78)
    assert rows[0]["performance.fps"] == pytest.approx(1000 / 12)
    assert output_csv.is_file()

