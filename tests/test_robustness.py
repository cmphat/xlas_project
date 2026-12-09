import numpy as np
import pytest

from src.evaluation.robustness import (
    add_salt_pepper_noise,
    compute_metric_degradation,
    generate_stress_variants,
    transform_boxes_xyxy,
)


def _sample_image() -> np.ndarray:
    horizontal = np.tile(np.arange(96, dtype=np.uint8), (64, 1))
    return np.dstack((horizontal, horizontal, horizontal))


def test_generate_all_stress_conditions_deterministically() -> None:
    image = _sample_image()

    first = generate_stress_variants(image, seed=7)
    second = generate_stress_variants(image, seed=7)

    assert list(first) == [
        "dark_50",
        "bright_40",
        "gaussian_sigma15",
        "gaussian_sigma25",
        "salt_pepper",
        "motion_blur_k9",
        "rotate_15",
        "rotate_30",
    ]
    assert all(variant.image.shape == image.shape for variant in first.values())
    assert np.array_equal(
        first["gaussian_sigma15"].image, second["gaussian_sigma15"].image
    )
    assert first["dark_50"].image.mean() < image.mean()
    assert first["bright_40"].image.mean() > image.mean()


def test_salt_pepper_changes_requested_pixels() -> None:
    image = np.full((10, 10, 3), 127, dtype=np.uint8)
    result = add_salt_pepper_noise(image, 0.10, np.random.default_rng(1))

    changed_pixels = np.any(result != image, axis=2).sum()
    assert changed_pixels == 10


def test_rotation_transforms_and_clips_boxes() -> None:
    image = _sample_image()
    rotated = generate_stress_variants(image)["rotate_15"]

    boxes = transform_boxes_xyxy(
        [[20, 10, 60, 40]],
        rotated.transform_matrix,
        image_width=image.shape[1],
        image_height=image.shape[0],
    )

    assert boxes.shape == (1, 4)
    assert np.all(boxes >= 0)
    assert boxes[0, 2] <= image.shape[1] - 1
    assert boxes[0, 3] <= image.shape[0] - 1


def test_metric_degradation_reports_absolute_and_percent_drop() -> None:
    rows = compute_metric_degradation(
        {"map50_95": 0.80},
        {"dark_50": {"map50_95": 0.60}},
        metric_names=["map50_95"],
    )

    assert rows[0]["map50_95_drop"] == pytest.approx(0.20)
    assert rows[0]["map50_95_drop_percent"] == pytest.approx(25.0)
