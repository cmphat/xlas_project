"""Shared YOLO inference contract for CLI, FastAPI, and web clients."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class YOLOPredictor:
    """Load one model and return a stable JSON-serializable detection schema."""

    def __init__(self, model_path: str | Path | None = None, model: Any = None) -> None:
        if model is None:
            if model_path is None:
                raise ValueError("Cần model_path hoặc model đã khởi tạo.")
            source = Path(model_path).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Không tìm thấy model: {source}")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Chưa cài ultralytics. Chạy: pip install -r requirements.txt"
                ) from exc
            model = YOLO(str(source))
        self.model = model

    def predict_bgr(
        self,
        image: np.ndarray,
        confidence: float = 0.25,
        image_size: int = 640,
        device: str | int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image phải là ảnh BGR HxWx3.")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence phải nằm trong [0,1].")
        arguments: dict[str, Any] = {
            "source": image,
            "conf": confidence,
            "imgsz": image_size,
            "verbose": False,
        }
        if device not in (None, ""):
            arguments["device"] = device

        started = perf_counter()
        results = self.model.predict(**arguments)
        latency_ms = (perf_counter() - started) * 1000.0
        if not results:
            return {
                "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
                "detections": [],
                "count": 0,
                "latency_ms": latency_ms,
            }

        result = results[0]
        names = getattr(result, "names", getattr(self.model, "names", {}))
        boxes_object = getattr(result, "boxes", None)
        detections: list[dict[str, Any]] = []
        if boxes_object is not None:
            boxes = _numpy(boxes_object.xyxy).reshape(-1, 4)
            classes = _numpy(boxes_object.cls).reshape(-1).astype(int)
            scores = _numpy(boxes_object.conf).reshape(-1)
            for box, class_id, score in zip(boxes, classes, scores, strict=True):
                if isinstance(names, dict):
                    class_name = str(names.get(int(class_id), class_id))
                else:
                    class_name = str(names[int(class_id)])
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": class_name,
                        "confidence": float(score),
                        "bbox": {
                            "x1": float(box[0]),
                            "y1": float(box[1]),
                            "x2": float(box[2]),
                            "y2": float(box[3]),
                        },
                    }
                )
        return {
            "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "detections": detections,
            "count": len(detections),
            "latency_ms": latency_ms,
        }

    @staticmethod
    def annotate(image: np.ndarray, prediction: dict[str, Any]) -> np.ndarray:
        canvas = image.copy()
        for detection in prediction.get("detections", []):
            box = detection["bbox"]
            start = (int(round(box["x1"])), int(round(box["y1"])))
            end = (int(round(box["x2"])), int(round(box["y2"])))
            cv2.rectangle(canvas, start, end, (40, 220, 120), 2)
            label = f"{detection['class_name']} {detection['confidence']:.0%}"
            cv2.putText(
                canvas,
                label,
                (start[0], max(18, start[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 220, 120),
                2,
                cv2.LINE_AA,
            )
        return canvas


def decode_image_bytes(content: bytes) -> np.ndarray:
    if not content:
        raise ValueError("Ảnh tải lên đang rỗng.")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Không giải mã được file ảnh.")
    return image
