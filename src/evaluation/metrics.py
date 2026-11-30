"""Evaluation metrics and comparison table scaffolds for traffic sign classification.

TODO: Triển khai tính Accuracy, Precision, Recall, F1 (macro/weighted), confusion matrix
và xuất bảng so sánh giữa các mô hình / kỹ thuật tiền xử lý.
"""

from __future__ import annotations

from typing import Any, Sequence


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    """Compute required classification metrics (Accuracy, Precision, Recall, F1).

    Includes both macro-averaged and weighted-averaged Precision, Recall, and F1-score.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.

    Returns:
        Dictionary mapping metric names to float values.
    """
    raise NotImplementedError(
        "TODO: Implement Accuracy, Precision, Recall, and F1 (macro & weighted)."
    )


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> Any:
    """Compute the confusion matrix for error analysis and visualization.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        labels: Optional ordered list of class indices.

    Returns:
        2D confusion matrix array.
    """
    raise NotImplementedError("TODO: Implement confusion matrix computation.")


def export_comparison_table(
    results: Sequence[dict[str, Any]],
    output_path: str | None = None,
) -> Any:
    """Format and optionally export a comparison table across models and preprocessing setups.

    Args:
        results: Sequence of experiment result dictionaries (model, preprocessing, metrics).
        output_path: Optional file path (e.g., CSV/Markdown) to save the comparison table.

    Returns:
        Structured table object (e.g., pandas DataFrame) or formatted string.
    """
    raise NotImplementedError("TODO: Implement comparison table generation and export.")
