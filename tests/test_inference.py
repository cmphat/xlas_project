from types import SimpleNamespace

import numpy as np
import pytest

from src.inference import YOLOPredictor, decode_image_bytes


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeModel:
    names = {0: "stop"}

    def predict(self, **kwargs):
        boxes = SimpleNamespace(
            xyxy=FakeTensor([[1, 2, 30, 40]]),
            cls=FakeTensor([0]),
            conf=FakeTensor([0.91]),
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


def test_predictor_returns_stable_contract_and_annotation() -> None:
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    predictor = YOLOPredictor(model=FakeModel())

    result = predictor.predict_bgr(image)
    annotated = predictor.annotate(image, result)

    assert result["count"] == 1
    assert result["detections"][0]["class_name"] == "stop"
    assert result["detections"][0]["confidence"] == pytest.approx(0.91)
    assert result["image"] == {"width": 60, "height": 50}
    assert np.any(annotated != image)


def test_decode_rejects_invalid_bytes() -> None:
    with pytest.raises(ValueError, match="giải mã"):
        decode_image_bytes(b"not-an-image")
