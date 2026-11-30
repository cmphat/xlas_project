"""Classical image-processing baseline scaffold: HOG + HSV Color Histogram + SVM.

TODO: Triển khai trích xuất đặc trưng HOG + biểu đồ màu HSV và phân loại bằng SVM.
"""

from __future__ import annotations

from typing import Any, Sequence


class ClassicalTrafficSignClassifier:
    """Baseline traffic sign classifier using HOG, HSV color histogram, and SVM."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize feature extractor and SVM hyperparameters.

        Args:
            config: Optional configuration dictionary for HOG, HSV bins, and SVM.
        """
        self.config = config or {}
        self.model: Any = None

    def extract_features(self, images: Sequence[Any]) -> Any:
        """Extract concatenated HOG and HSV color histogram feature vectors.

        Args:
            images: Sequence of preprocessed images.

        Returns:
            2D feature matrix of shape (num_samples, num_features).
        """
        raise NotImplementedError("TODO: Implement HOG + HSV color histogram feature extraction.")

    def train(self, images: Sequence[Any], labels: Sequence[int]) -> Any:
        """Extract features and fit the SVM classifier on training data.

        Args:
            images: Sequence of training images.
            labels: Ground-truth integer class labels.

        Returns:
            Trained SVM model instance.
        """
        raise NotImplementedError("TODO: Implement SVM training with scikit-learn.")

    def predict(self, images: Sequence[Any]) -> dict[str, Any]:
        """Predict traffic sign classes and confidence scores for input images.

        Args:
            images: Sequence of preprocessed images.

        Returns:
            Dictionary containing predicted class indices and optional probabilities/scores.
        """
        raise NotImplementedError("TODO: Implement SVM inference and probability output.")


def extract_features(images: Sequence[Any], config: dict[str, Any] | None = None) -> Any:
    """Module-level scaffold for extracting HOG + HSV histogram features.

    Args:
        images: Sequence of preprocessed images.
        config: Optional HOG and HSV histogram parameters.

    Returns:
        Feature matrix for classical ML classifiers.
    """
    raise NotImplementedError("TODO: Implement extract_features (HOG + HSV histogram).")


def train(
    features: Any,
    labels: Sequence[int],
    config: dict[str, Any] | None = None,
) -> Any:
    """Module-level scaffold for training an SVM classifier on extracted features.

    Args:
        features: 2D feature matrix.
        labels: Ground-truth integer class labels.
        config: Optional SVM hyperparameters.

    Returns:
        Trained SVM model object.
    """
    raise NotImplementedError("TODO: Implement SVM train function.")


def predict(model: Any, features: Any) -> dict[str, Any]:
    """Module-level scaffold for predicting labels using a trained SVM model.

    Args:
        model: Trained SVM model object.
        features: 2D feature matrix.

    Returns:
        Dictionary with predicted labels and confidence scores.
    """
    raise NotImplementedError("TODO: Implement SVM predict function.")
