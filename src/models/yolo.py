"""YOLO detection training helpers owned by member P (criterion P-1.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class DatasetConfigError(ValueError):
    """Raised when the YOLO dataset configuration is incomplete or invalid."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and fail with a clear message for malformed files."""
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file YAML: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as file:
        content = yaml.safe_load(file)

    if not isinstance(content, dict):
        raise DatasetConfigError(f"YAML phải chứa một mapping: {yaml_path}")
    return content


def _dataset_root(data_yaml: Path, config: dict[str, Any]) -> Path:
    configured_root = config.get("path")
    if configured_root is None:
        return data_yaml.parent

    root = Path(str(configured_root)).expanduser()
    if not root.is_absolute():
        root = data_yaml.parent / root
    return root.resolve()


def _validate_split(root: Path, split_name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise DatasetConfigError(
            f"Khóa '{split_name}' trong data.yaml phải là một đường dẫn chuỗi."
        )

    # URL và dataset tích hợp do Ultralytics tự xử lý.
    if "://" in value:
        return

    split_path = Path(value).expanduser()
    if not split_path.is_absolute():
        split_path = root / split_path
    if not split_path.exists():
        raise DatasetConfigError(
            f"Không tìm thấy dữ liệu '{split_name}': {split_path.resolve()}"
        )


def validate_dataset_yaml(path: str | Path) -> dict[str, Any]:
    """Validate the minimum contract required for YOLO object detection."""
    data_yaml = Path(path).expanduser().resolve()
    config = load_yaml(data_yaml)

    missing = [key for key in ("train", "val", "names") if key not in config]
    if missing:
        raise DatasetConfigError(
            "data.yaml thiếu khóa bắt buộc: " + ", ".join(missing)
        )

    names = config["names"]
    if isinstance(names, dict):
        class_count = len(names)
    elif isinstance(names, list):
        class_count = len(names)
    else:
        raise DatasetConfigError("Khóa 'names' phải là list hoặc mapping.")

    if class_count == 0:
        raise DatasetConfigError("Danh sách lớp trong 'names' đang rỗng.")

    declared_count = config.get("nc")
    if declared_count is not None and declared_count != class_count:
        raise DatasetConfigError(
            f"nc={declared_count} không khớp với {class_count} lớp trong names."
        )

    root = _dataset_root(data_yaml, config)
    _validate_split(root, "train", config["train"])
    _validate_split(root, "val", config["val"])
    if config.get("test") is not None:
        _validate_split(root, "test", config["test"])

    return config


def build_training_arguments(
    project_config: dict[str, Any],
    project_root: str | Path,
    data_yaml: str | Path | None = None,
    smoke_test: bool = False,
    device: str | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Translate the project YAML into arguments accepted by Ultralytics."""
    root = Path(project_root).resolve()
    training = project_config.get("training", {})
    yolo = training.get("yolo")
    if not isinstance(yolo, dict):
        raise ValueError("configs/config.yaml thiếu mục training.yolo.")

    paths = project_config.get("paths", {})
    configured_data = data_yaml or yolo.get("data_yaml")
    if not configured_data:
        raise ValueError("Chưa cấu hình training.yolo.data_yaml.")

    resolved_data = Path(configured_data).expanduser()
    if not resolved_data.is_absolute():
        resolved_data = root / resolved_data

    output_dir = Path(paths.get("detection_runs_dir", "outputs/runs/detect"))
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    selected_device = device if device is not None else yolo.get("device")
    args: dict[str, Any] = {
        "data": str(resolved_data.resolve()),
        "epochs": 3 if smoke_test else int(yolo.get("epochs", 100)),
        "imgsz": int(yolo.get("image_size", 640)),
        "batch": int(yolo.get("batch_size", 16)),
        "patience": int(yolo.get("patience", 20)),
        "workers": int(yolo.get("workers", 4)),
        "optimizer": str(yolo.get("optimizer", "auto")),
        "project": str(output_dir.resolve()),
        "name": run_name or str(yolo.get("run_name", "baseline")),
        "seed": int(project_config.get("project", {}).get("seed", 42)),
        "deterministic": bool(yolo.get("deterministic", True)),
        "amp": bool(yolo.get("amp", True)),
        "plots": bool(yolo.get("plots", True)),
        "save_period": int(yolo.get("save_period", 10)),
        "close_mosaic": int(yolo.get("close_mosaic", 10)),
    }
    optional_arguments = {
        "cos_lr": bool,
        "degrees": float,
        "translate": float,
        "scale": float,
        "shear": float,
        "perspective": float,
        "hsv_h": float,
        "hsv_s": float,
        "hsv_v": float,
        "mosaic": float,
        "mixup": float,
        "fliplr": float,
        "flipud": float,
    }
    for key, converter in optional_arguments.items():
        if key in yolo:
            args[key] = converter(yolo[key])
    if selected_device not in (None, ""):
        args["device"] = selected_device
    return args


def train_yolo(model_name: str, arguments: dict[str, Any]) -> Any:
    """Validate the dataset contract, then start an Ultralytics training run."""
    validate_dataset_yaml(arguments["data"])
    Path(arguments["project"]).mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài Ultralytics. Chạy: pip install -r requirements.txt"
        ) from exc

    model = YOLO(model_name)
    return model.train(**arguments)

