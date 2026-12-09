import cv2
import numpy as np

from fastapi.testclient import TestClient

from src.inference import YOLOPredictor
from tests.test_inference import FakeModel


def test_health_and_predict_api() -> None:
    from server.app import app, get_yolo_predictor

    app.dependency_overrides[get_yolo_predictor] = lambda: YOLOPredictor(model=FakeModel())
    client = TestClient(app)
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    try:
        health = client.get("/health")
        response = client.post(
            "/predict/yolo",
            files={"file": ("sample.jpg", encoded.tobytes(), "image/jpeg")},
        )
    finally:
        app.dependency_overrides.pop(get_yolo_predictor, None)

    assert health.status_code == 200
    assert response.status_code == 200
    assert response.json()["count"] == 1
