"""Quantitative & qualitative evaluation suite for traffic-sign recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: np.ndarray | None = None,
    classes: Sequence[int] | None = None,
) -> dict[str, float]:
    """Compute Accuracy, Macro/Weighted Precision, Recall, F1, and optional Top-K accuracy."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty and have equal lengths")

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if probabilities is not None and classes is not None:
        cls_arr = np.asarray(classes)
        y_arr = np.asarray(y_true)
        for k in (3, 5):
            kk = min(k, probabilities.shape[1])
            top_idx = np.argsort(-probabilities, axis=1)[:, :kk]
            top_cls = cls_arr[top_idx]
            hits = np.any(top_cls == y_arr[:, None], axis=1)
            metrics[f"top_{k}_accuracy"] = float(np.mean(hits))

    return metrics


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] | None = None,
) -> np.ndarray:
    """Return an ordered 2D confusion matrix."""
    return confusion_matrix(y_true, y_pred, labels=labels)


def compute_per_class_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] | None = None,
    class_codes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build a detailed per-class Precision/Recall/F1/Support table."""
    labels = sorted(set(int(x) for x in y_true) | set(int(x) for x in y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    rows = []
    for idx, cid in enumerate(labels):
        code = class_codes[cid] if class_codes and cid < len(class_codes) else f"ID-{cid:02d}"
        name = class_names[cid] if class_names and cid < len(class_names) else f"Class {cid}"
        rows.append(
            {
                "class_id": cid,
                "qcvn_code": code,
                "class_name": name,
                "support": int(sup[idx]),
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1_score": round(float(f1[idx]), 4),
            }
        )
    return pd.DataFrame(rows)


def find_top_confused_pairs(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] | None = None,
    class_codes: Sequence[str] | None = None,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Identify the most frequent off-diagonal misclassifications for error analysis."""
    labels = sorted(set(int(x) for x in y_true) | set(int(x) for x in y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1)
    pairs: list[dict[str, Any]] = []
    for i, true_cid in enumerate(labels):
        for j, pred_cid in enumerate(labels):
            if i == j or cm[i, j] == 0:
                continue
            count = int(cm[i, j])
            rate = float(count / max(1, int(row_sums[i])))
            t_code = class_codes[true_cid] if class_codes and true_cid < len(class_codes) else f"ID-{true_cid}"
            p_code = class_codes[pred_cid] if class_codes and pred_cid < len(class_codes) else f"ID-{pred_cid}"
            t_name = class_names[true_cid] if class_names and true_cid < len(class_names) else f"Class {true_cid}"
            p_name = class_names[pred_cid] if class_names and pred_cid < len(class_names) else f"Class {pred_cid}"
            pairs.append(
                {
                    "true_id": true_cid,
                    "true_code": t_code,
                    "true_name": t_name,
                    "pred_id": pred_cid,
                    "pred_code": p_code,
                    "pred_name": p_name,
                    "count": count,
                    "true_class_support": int(row_sums[i]),
                    "confusion_rate": round(rate, 4),
                }
            )
    pairs.sort(key=lambda item: (item["count"], item["confusion_rate"]), reverse=True)
    return pairs[:top_n]


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body]) + "\n"


def export_comparison_table(
    results: Sequence[dict[str, Any]],
    output_path: str | None = None,
) -> pd.DataFrame:
    """Format experiment comparison results and export CSV or Markdown without extra deps."""
    table = pd.json_normalize(list(results))
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".md", ".markdown"}:
            path.write_text(_dataframe_to_markdown(table), encoding="utf-8")
        else:
            table.to_csv(path, index=False, encoding="utf-8-sig")
    return table
