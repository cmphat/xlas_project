"""Image preprocessing pipeline scaffold for Vietnamese traffic sign recognition.

TODO: Triển khai các hàm tiền xử lý ảnh thực tế bằng OpenCV/NumPy ở bước tiếp theo.
"""

from __future__ import annotations

from typing import Any


def resize_image(image: Any, size: tuple[int, int] = (64, 64)) -> Any:
    """Resize an input image to the target (width, height) dimensions.

    Args:
        image: Input image array.
        size: Target dimensions as (width, height), mặc định (64, 64).

    Returns:
        Resized image array.
    """
    raise NotImplementedError("TODO: Implement resize_image using OpenCV/Pillow.")


def normalize_image(
    image: Any,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> Any:
    """Normalize pixel values of an image.

    Args:
        image: Input image array.
        mean: Optional per-channel mean for standardization.
        std: Optional per-channel standard deviation for standardization.

    Returns:
        Normalized floating-point image array.
    """
    raise NotImplementedError("TODO: Implement normalize_image.")


def apply_clahe(
    image: Any,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> Any:
    """Enhance local contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Args:
        image: Input RGB/BGR image array.
        clip_limit: Contrast limiting threshold.
        tile_grid_size: Grid size for histogram equalization.

    Returns:
        Contrast-enhanced image array.
    """
    raise NotImplementedError("TODO: Implement apply_clahe (e.g., on LAB L-channel).")


def denoise_image(
    image: Any,
    method: str = "gaussian",
    kernel_size: int = 3,
) -> Any:
    """Apply image denoising filter (e.g., Gaussian, Median, Bilateral).

    Args:
        image: Input image array.
        method: Denoising algorithm name.
        kernel_size: Odd kernel size for spatial filtering.

    Returns:
        Denoised image array.
    """
    raise NotImplementedError("TODO: Implement denoise_image.")


def augment_image(
    image: Any,
    rotation_deg: float = 10.0,
    brightness_delta: float = 0.15,
    allow_horizontal_flip: bool = False,
) -> Any:
    """Apply label-preserving data augmentation for traffic sign images.

    LƯU Ý QUAN TRỌNG:
        KHÔNG sử dụng horizontal flip (lật ngang) cho các biển báo có tính định hướng
        (ví dụ: cấm rẽ trái, cấm rẽ phải, hướng đi bắt buộc sang trái/phải) vì sẽ làm
        sai lệch hoàn toàn ý nghĩa nhãn lớp. Tham số `allow_horizontal_flip` phải giữ
        False mặc định và chỉ xem xét cho lớp đối xứng nếu có kiểm soát nhãn.

    Args:
        image: Input image array.
        rotation_deg: Maximum small rotation angle in degrees.
        brightness_delta: Maximum relative brightness variation.
        allow_horizontal_flip: Must remain False for directional traffic signs.

    Returns:
        Augmented image array.
    """
    raise NotImplementedError("TODO: Implement safe traffic-sign augmentation (no horizontal flip for directional signs).")


def run_preprocessing_pipeline(
    image: Any,
    config: dict[str, Any] | None = None,
) -> Any:
    """Execute the configured sequence of preprocessing steps on a single image.

    Args:
        image: Raw input image array.
        config: Optional preprocessing configuration dictionary.

    Returns:
        Preprocessed image ready for feature extraction or model inference.
    """
    raise NotImplementedError("TODO: Chain resize, denoise, CLAHE, normalize, and optional augment.")
