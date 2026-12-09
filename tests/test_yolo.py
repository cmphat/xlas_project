from pathlib import Path

import pytest
import yaml

from src.models.yolo import (
    DatasetConfigError,
    build_training_arguments,
    validate_dataset_yaml,
)


def _write_dataset_yaml(tmp_path: Path, names: list[str]) -> Path:
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir(parents=True)
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "names": names,
                "nc": len(names),
            }
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_validate_dataset_yaml_accepts_minimum_contract(tmp_path: Path) -> None:
    data_yaml = _write_dataset_yaml(tmp_path, ["stop", "speed_limit"])

    result = validate_dataset_yaml(data_yaml)

    assert result["names"] == ["stop", "speed_limit"]


def test_validate_dataset_yaml_rejects_empty_names(tmp_path: Path) -> None:
    data_yaml = _write_dataset_yaml(tmp_path, [])

    with pytest.raises(DatasetConfigError, match="đang rỗng"):
        validate_dataset_yaml(data_yaml)


def test_smoke_test_overrides_epochs(tmp_path: Path) -> None:
    config = {
        "project": {"seed": 7},
        "paths": {"detection_runs_dir": "outputs/runs/detect"},
        "training": {
            "yolo": {
                "data_yaml": "data/dataset.yaml",
                "epochs": 100,
                "run_name": "baseline",
            }
        },
    }

    args = build_training_arguments(config, tmp_path, smoke_test=True)

    assert args["epochs"] == 3
    assert args["seed"] == 7

