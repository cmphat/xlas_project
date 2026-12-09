import cv2
import numpy as np
import pytest

from src.preprocessing.adaptive import (
    adaptive_gamma_clahe,
    create_ablation_variants,
    measure_luminance,
    select_enhancement,
    smooth_adaptive_luminance,
)


def _solid(value: int) -> np.ndarray:
    return np.full((64, 64, 3), value, dtype=np.uint8)


@pytest.mark.parametrize(
    ("value", "expected_lighting", "gamma_relation"),
    [(20, "dark", "below"), (128, "normal", "equal"), (245, "bright", "above")],
)
def test_select_enhancement_by_lighting(
    value: int, expected_lighting: str, gamma_relation: str
) -> None:
    decision = select_enhancement(_solid(value))

    assert decision.lighting == expected_lighting
    if gamma_relation == "below":
        assert decision.gamma < 1.0
    elif gamma_relation == "above":
        assert decision.gamma > 1.0
    else:
        assert decision.gamma == 1.0


def test_dark_image_is_brightened_before_clahe() -> None:
    image = _solid(20)

    enhanced, decision = adaptive_gamma_clahe(image)

    assert decision.lighting == "dark"
    assert measure_luminance(enhanced)[0] > measure_luminance(image)[0]
    assert enhanced.dtype == np.uint8
    assert enhanced.shape == image.shape


def test_ablation_has_controlled_variants() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.rectangle(image, (16, 16), (48, 48), (80, 80, 80), -1)

    variants, decision = create_ablation_variants(image)

    assert list(variants) == [
        "baseline",
        "fixed_clahe",
        "adaptive_gamma",
        "adaptive_gamma_clahe",
        "smooth_luminance",
    ]
    assert np.array_equal(variants["baseline"], image)
    assert decision.lighting == "dark"


def test_rejects_non_uint8_image() -> None:
    with pytest.raises(ValueError, match="uint8"):
        select_enhancement(np.zeros((8, 8, 3), dtype=np.float32))


def test_smooth_luminance_leaves_good_high_contrast_scene_unchanged() -> None:
    image = np.empty((64, 64, 3), dtype=np.uint8)
    image[:, :32] = 35
    image[:, 32:] = 220

    enhanced, decision = smooth_adaptive_luminance(image)

    assert decision.blend_strength == 0.0
    assert np.array_equal(enhanced, image)


def test_smooth_luminance_brightens_dark_scene_conservatively() -> None:
    image = _solid(25)

    enhanced, decision = smooth_adaptive_luminance(image)

    assert decision.gamma < 1.0
    assert 0.0 < decision.blend_strength <= 0.70
    assert measure_luminance(enhanced)[0] > measure_luminance(image)[0]

