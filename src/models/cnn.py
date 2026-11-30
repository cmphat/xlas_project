"""Deep learning model scaffolds: Custom CNN and Transfer Learning (MobileNetV2 / ResNet18).

Lưu ý: Không import `torch` / `torchvision` ở mức module; chỉ dùng lazy import bên trong hàm
để module không lỗi khi môi trường chưa cài đặt PyTorch.
"""

from __future__ import annotations

from typing import Any


def build_custom_cnn(num_classes: int, input_channels: int = 3) -> Any:
    """Build a lightweight custom CNN architecture for traffic sign classification.

    Args:
        num_classes: Number of target traffic sign classes.
        input_channels: Number of input image channels (default 3 for RGB).

    Returns:
        PyTorch `nn.Module` instance representing the custom CNN.
    """
    import torch  # noqa: F401 - lazy import inside function
    import torch.nn as nn  # noqa: F401 - lazy import inside function

    raise NotImplementedError("TODO: Define and return Custom CNN nn.Module.")


def build_transfer_model(
    backbone: str = "mobilenet_v2",
    num_classes: int = 1,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> Any:
    """Build a transfer learning classifier based on MobileNetV2 or ResNet18.

    Args:
        backbone: Supported backbone name ('mobilenet_v2' or 'resnet18').
        num_classes: Number of target traffic sign classes.
        pretrained: Whether to load ImageNet pretrained weights.
        freeze_backbone: Whether to freeze feature extractor layers.

    Returns:
        PyTorch `nn.Module` instance with replaced classification head.
    """
    import torch  # noqa: F401 - lazy import inside function
    import torchvision.models as tv_models  # noqa: F401 - lazy import inside function

    raise NotImplementedError("TODO: Implement MobileNetV2 and ResNet18 transfer learning models.")


def train_cnn_model(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a PyTorch CNN model and record loss/accuracy history per epoch.

    Args:
        model: PyTorch `nn.Module` model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        config: Training hyperparameters (epochs, batch_size, optimizer, lr).

    Returns:
        Training history dictionary (train_loss, val_loss, train_acc, val_acc).
    """
    import torch  # noqa: F401 - lazy import inside function

    raise NotImplementedError("TODO: Implement PyTorch training loop and checkpointing.")


def predict_cnn(model: Any, image_tensor: Any) -> dict[str, Any]:
    """Run inference for a single image tensor or batch using a trained CNN model.

    Args:
        model: Trained PyTorch `nn.Module` in evaluation mode.
        image_tensor: Preprocessed input tensor.

    Returns:
        Dictionary containing predicted class index and probability distribution.
    """
    import torch  # noqa: F401 - lazy import inside function

    raise NotImplementedError("TODO: Implement CNN inference with softmax probabilities.")
