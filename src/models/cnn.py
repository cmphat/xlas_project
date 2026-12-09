"""Custom CNN and transfer-learning classifiers retained for controlled comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_custom_cnn(num_classes: int, input_channels: int = 3) -> Any:
    """Build a compact 4-block convolutional traffic-sign classifier."""
    if num_classes < 2 or input_channels <= 0:
        raise ValueError("num_classes phải >= 2 và input_channels phải > 0.")
    import torch.nn as nn

    def block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(input_channels, 32),
        block(32, 64),
        block(64, 128),
        block(128, 192),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(0.35),
        nn.Linear(192, num_classes),
    )


def build_transfer_model(
    backbone: str = "mobilenet_v2",
    num_classes: int = 1,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> Any:
    """Build MobileNetV2 or ResNet18 with a replaced classification head."""
    if num_classes < 2:
        raise ValueError("num_classes phải >= 2.")
    import torch.nn as nn
    import torchvision.models as models

    name = backbone.lower().strip()
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        if freeze_backbone:
            for parameter in model.features.parameters():
                parameter.requires_grad = False
        input_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(input_features, num_classes)
        return model
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False
        input_features = model.fc.in_features
        model.fc = nn.Linear(input_features, num_classes)
        return model
    raise ValueError("backbone phải là mobilenet_v2 hoặc resnet18.")


def _batch_accuracy(logits: Any, labels: Any) -> int:
    return int((logits.argmax(dim=1) == labels).sum().item())


def train_cnn_model(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train, validate, and optionally checkpoint the best classifier."""
    import torch
    import torch.nn as nn

    cfg = config or {}
    epochs = int(cfg.get("epochs", 20))
    learning_rate = float(cfg.get("learning_rate", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    device_name = str(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint_path = cfg.get("checkpoint_path")
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs và learning_rate phải lớn hơn 0.")

    device = torch.device(device_name)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_name = str(cfg.get("optimizer", "adam")).lower()
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            trainable, lr=learning_rate, momentum=0.9, weight_decay=weight_decay
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.AdamW(
            trainable, lr=learning_rate, weight_decay=weight_decay
        )
    else:
        raise ValueError("optimizer phải là adam hoặc sgd.")

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": None,
        "best_val_loss": float("inf"),
        "device": device_name,
    }
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_samples = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            train_loss += float(loss.item()) * batch_size
            train_correct += _batch_accuracy(logits, labels)
            train_samples += batch_size
        if train_samples == 0:
            raise ValueError("train_loader không có mẫu.")

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                logits = model(inputs)
                loss = criterion(logits, labels)
                batch_size = labels.size(0)
                val_loss += float(loss.item()) * batch_size
                val_correct += _batch_accuracy(logits, labels)
                val_samples += batch_size
        if val_samples == 0:
            raise ValueError("val_loader không có mẫu.")

        epoch_train_loss = train_loss / train_samples
        epoch_val_loss = val_loss / val_samples
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(train_correct / train_samples)
        history["val_acc"].append(val_correct / val_samples)
        if epoch_val_loss < history["best_val_loss"]:
            history["best_val_loss"] = epoch_val_loss
            history["best_epoch"] = epoch
            if checkpoint_path:
                destination = Path(checkpoint_path).expanduser().resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": epoch_val_loss,
                    },
                    destination,
                )
    return history


def predict_cnn(model: Any, image_tensor: Any) -> dict[str, Any]:
    """Run softmax inference for a CHW image or BCHW batch."""
    import torch

    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 4:
        raise ValueError("image_tensor phải có dạng CHW hoặc BCHW.")
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.to(device))
        probabilities = torch.softmax(logits, dim=1)
        confidence, labels = probabilities.max(dim=1)
    return {
        "labels": labels.cpu(),
        "confidence": confidence.cpu(),
        "probabilities": probabilities.cpu(),
    }
