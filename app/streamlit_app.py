"""Streamlit web demo scaffold for XLAS Topic 19: Vietnamese Traffic Sign Recognition.

Lưu ý:
- Đây chỉ là khung giao diện placeholder, chưa tích hợp mô hình thật.
- Import `streamlit` được thực hiện lazy bên trong `main()` để tệp không lỗi khi chưa cài đặt.
"""

from __future__ import annotations

from typing import Any


def render_sidebar(st: Any) -> dict[str, Any]:
    """Render sidebar controls to choose model type and preprocessing options (placeholder).

    Args:
        st: Imported Streamlit module.

    Returns:
        Dictionary of selected UI options (model_name, use_clahe, use_denoise).
    """
    raise NotImplementedError("TODO: Render model selector and preprocessing toggles in sidebar.")


def render_upload_section(st: Any) -> Any:
    """Render image uploader widget for traffic sign input images (placeholder).

    Args:
        st: Imported Streamlit module.

    Returns:
        Uploaded image object or None.
    """
    raise NotImplementedError("TODO: Render Streamlit file uploader / optional camera input.")


def render_prediction_placeholder(
    st: Any,
    image: Any,
    options: dict[str, Any],
) -> None:
    """Display original image, preprocessed preview, and placeholder prediction results.

    Args:
        st: Imported Streamlit module.
        image: Uploaded image object.
        options: Selected model and preprocessing options.
    """
    raise NotImplementedError("TODO: Render prediction label, confidence score, and image preview.")


def main() -> None:
    """Entry point for the Streamlit web demo application."""
    import streamlit as st  # noqa: F401 - lazy import inside main()

    raise NotImplementedError(
        "TODO: Wire up Streamlit title, sidebar options, upload widget, and prediction placeholder."
    )


if __name__ == "__main__":
    main()
