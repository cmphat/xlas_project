"""Tactical Realtime Surveillance Camera Server (FastAPI + WebSocket + HUD Overlay).

Features:
- Preloads trained `ClassicalTrafficSignClassifier` (`classical_svm.pkl`) in RAM on startup
  for sub-millisecond per-crop classification latency.
- Selectable camera acquisition profiles on mobile/PC:
    * SD (640x480) High-FPS
    * HD (1280x720) Balanced Surveillance
    * FullHD (1920x1080) Long-Range Precision
- Backpressure-aware WebSocket streaming (sends next frame immediately upon server ACK,
  eliminating frame-queue lag) + live HTML5 Canvas bounding-box HUD with Vietnamese labels,
  QCVN codes, FPS counter, server latency, and fallback high-res photo upload for HTTP LAN.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from functools import lru_cache
import pickle
import time
from typing import Any

from src.models.classical import ClassicalTrafficSignClassifier, recognize_scene
from src.preprocessing.pipeline import correct_color_cast, measure_image_quality
from src.inference import YOLOPredictor, decode_image_bytes
import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, WebSocket
from fastapi.responses import HTMLResponse
from starlette.websockets import WebSocketDisconnect

DEFAULT_CKPT = Path("outputs/checkpoints/classical_svm.pkl")
YOLO_CKPT = Path(__file__).resolve().parents[1] / "outputs" / "checkpoints" / "best.pt"
_CLASSIFIER_CACHE: dict[str, Any] = {"mtime": None, "model": None}


@lru_cache(maxsize=1)
def get_yolo_predictor() -> YOLOPredictor:
    try:
        return YOLOPredictor(model_path=YOLO_CKPT)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def get_classifier() -> ClassicalTrafficSignClassifier | None:
    if not DEFAULT_CKPT.exists():
        return None
    mtime = DEFAULT_CKPT.stat().st_mtime
    if _CLASSIFIER_CACHE["model"] is None or _CLASSIFIER_CACHE["mtime"] != mtime:
        with DEFAULT_CKPT.open("rb") as handle:
            loaded = pickle.load(handle)
        if isinstance(loaded, ClassicalTrafficSignClassifier):
            _CLASSIFIER_CACHE["model"] = loaded
            _CLASSIFIER_CACHE["mtime"] = mtime
    return _CLASSIFIER_CACHE["model"]


@asynccontextmanager
async def _lifespan(_: FastAPI):
    get_classifier()
    yield


app = FastAPI(title="Vietnamese Traffic Sign Tactical Camera Server", lifespan=_lifespan)

HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hệ thống Camera Giám sát Biển báo QCVN</title>
<style>
  :root { --bg:#0b131b; --card:#14212d; --accent:#00d2ff; --ok:#2ecc71; --warn:#f39c12; --err:#e74c3c; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:#ecf0f1; margin:0; padding:14px; }
  .wrap { max-width:1080px; margin:auto; }
  h2 { margin:0 0 8px; font-size:1.25rem; color:var(--accent); }
  .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; background:var(--card); padding:10px 12px; border-radius:10px; margin-bottom:10px; }
  select, button, input[type=file] { background:#1f3244; color:#fff; border:1px solid #34506b; border-radius:6px; padding:8px 12px; font-size:0.9rem; cursor:pointer; }
  button.primary { background:#0984e3; border-color:#0984e3; font-weight:600; }
  button.danger { background:#c0392b; border-color:#c0392b; }
  .hud-stats { display:grid; grid-template-columns:repeat(auto-fit, minmax(140px,1fr)); gap:8px; margin-bottom:10px; }
  .stat { background:var(--card); padding:8px 10px; border-radius:8px; border-left:3px solid var(--accent); font-size:0.85rem; }
  .stat b { display:block; font-size:1.05rem; margin-top:2px; }
  .stage { position:relative; width:100%; background:#05080c; border-radius:10px; overflow:hidden; border:1px solid #243b53; }
  video { display:none; }
  canvas { width:100%; height:auto; display:block; }
  .list { margin-top:10px; background:var(--card); border-radius:10px; padding:10px 12px; font-size:0.88rem; }
  .ok { color:var(--ok); } .bad { color:var(--err); }
</style>
</head>
<body>
<div class="wrap">
  <h2>TRUNG TÂM CAMERA GIÁM SÁT & ĐỊNH DANH BIỂN BÁO THỜI GIAN THỰC (QCVN 41:2019)</h2>
  <div class="bar">
    <select id="res">
      <option value="1280x720" selected>HD 1280×720 (Chuẩn Giám sát)</option>
      <option value="1920x1080">FullHD 1920×1080 (Tầm xa / Độ nét cao)</option>
      <option value="640x480">SD 640×480 (Tốc độ cực cao)</option>
    </select>
    <label><input type="checkbox" id="cc" checked> Chuẩn màu tự động</label>
    <button id="start" class="primary">Bật Camera Realtime</button>
    <button id="stop" class="danger">Dừng</button>
    <input type="file" id="upload" accept="image/*" capture="environment" title="Chụp/Tải ảnh gốc (Dự phòng khi HTTP chặn camera)">
  </div>

  <div class="hud-stats">
    <div class="stat">Trạng thái<b id="status">Sẵn sàng</b></div>
    <div class="stat">Độ phân giải<b id="resInfo">--</b></div>
    <div class="stat">Độ trễ Xử lý / Tốc độ<b id="latInfo">-- ms | -- FPS</b></div>
    <div class="stat">Độ nét / Lệch màu<b id="qualInfo">--</b></div>
  </div>

  <div class="stage">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="view" width="1280" height="720"></canvas>
    <canvas id="capture" hidden></canvas>
  </div>

  <div class="list" id="detList">Chưa có mục tiêu nào được khóa.</div>
</div>

<script>
const video = document.getElementById('video');
const view = document.getElementById('view');
const vctx = view.getContext('2d');
const cap = document.getElementById('capture');
const cctx = cap.getContext('2d');
let stream = null, socket = null, running = false, inflight = false;
let latestDetections = [], lastFpsTs = performance.now(), framesDone = 0, fps = 0;

function setStatus(msg, ok=true) {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className = ok ? 'ok' : 'bad';
}

function drawOverlay(sourceElem, w, h, detections) {
  view.width = w; view.height = h;
  vctx.drawImage(sourceElem, 0, 0, w, h);
  const lineW = Math.max(2, Math.round(w / 380));
  vctx.lineWidth = lineW;
  vctx.font = `bold ${Math.max(13, Math.round(w / 68))}px sans-serif`;
  detections.forEach((d, idx) => {
    const [x1, y1, x2, y2] = d.bbox;
    const color = d.dominant_color === 'red' ? '#ff4757' : d.dominant_color === 'blue' ? '#1e90ff' : '#ffa502';
    vctx.strokeStyle = color;
    vctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `#${idx+1} ${d.code} ${d.label} (${(d.confidence*100).toFixed(0)}%)`;
    const tw = vctx.measureText(label).width + 12;
    const th = Math.max(22, Math.round(w / 46));
    const ty = Math.max(0, y1 - th);
    vctx.fillStyle = color;
    vctx.fillRect(x1, ty, tw, th);
    vctx.fillStyle = '#ffffff';
    vctx.fillText(label, x1 + 6, ty + th - 6);
  });
}

function updateTelemetry(r) {
  framesDone++;
  const now = performance.now();
  if (now - lastFpsTs >= 1000) {
    fps = (framesDone * 1000 / (now - lastFpsTs)).toFixed(1);
    framesDone = 0; lastFpsTs = now;
  }
  document.getElementById('resInfo').textContent = `${r.width}×${r.height} (${r.classifier_loaded ? 'SVM Ready' : 'Proposal'})`;
  document.getElementById('latInfo').textContent = `${r.inference_ms} ms | ${fps} FPS`;
  if (r.quality) {
    document.getElementById('qualInfo').textContent = `Lap: ${r.quality.sharpness_laplacian} | Cast: ${r.quality.color_cast_index}`;
  }
  const listEl = document.getElementById('detList');
  if (!r.detections || r.detections.length === 0) {
    listEl.innerHTML = 'Không phát hiện biển báo phản quang trong khung hình hiện tại.';
  } else {
    listEl.innerHTML = r.detections.map((d, i) =>
      `<div><b>#${i+1} [${d.code}] ${d.label}</b> — Tin cậy: <b>${(d.confidence*100).toFixed(1)}%</b> | Chất liệu: ${d.material_score ?? '-'} | Hình học: ${d.shape_type ?? '-'}</div>`
    ).join('');
  }
}

function pumpFrame() {
  if (!running || inflight || !socket || socket.readyState !== 1 || !video.videoWidth) return;
  inflight = true;
  const w = video.videoWidth, h = video.videoHeight;
  cap.width = w; cap.height = h;
  cctx.drawImage(video, 0, 0, w, h);
  drawOverlay(video, w, h, latestDetections);
  cap.toBlob(blob => {
    if (blob && socket && socket.readyState === 1) {
      socket.send(blob);
    } else {
      inflight = false;
    }
  }, 'image/jpeg', 0.88);
}

async function startCamera() {
  stopCamera();
  const [idealW, idealH] = document.getElementById('res').value.split('x').map(Number);
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: idealW }, height: { ideal: idealH } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    const cc = document.getElementById('cc').checked ? '1' : '0';
    const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    socket = new WebSocket(`${proto}${location.host}/live?color_constancy=${cc}`);
    socket.onopen = () => {
      running = true; inflight = false;
      setStatus('Đang giám sát thời gian thực', true);
      pumpFrame();
    };
    socket.onmessage = e => {
      inflight = false;
      const r = JSON.parse(e.data);
      latestDetections = r.detections || [];
      drawOverlay(video, video.videoWidth, video.videoHeight, latestDetections);
      updateTelemetry(r);
      if (running) requestAnimationFrame(pumpFrame);
    };
    socket.onclose = () => { running = false; setStatus('Đã ngắt kết nối WebSocket', false); };
  } catch (err) {
    setStatus('Trình duyệt chặn camera (hãy dùng HTTPS hoặc nút Chụp/Tải ảnh bên trên): ' + err.message, false);
  }
}

function stopCamera() {
  running = false; inflight = false;
  if (socket) { socket.close(); socket = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  setStatus('Đã dừng', true);
}

document.getElementById('start').onclick = startCamera;
document.getElementById('stop').onclick = stopCamera;
document.getElementById('upload').onchange = async (ev) => {
  const file = ev.target.files[0];
  if (!file) return;
  setStatus('Đang phân tích ảnh độ phân giải gốc...', true);
  const fd = new FormData();
  fd.append('file', file);
  const cc = document.getElementById('cc').checked;
  const resp = await fetch(`/predict?color_constancy=${cc}`, { method: 'POST', body: fd });
  const r = await resp.json();
  const bmp = await createImageBitmap(file);
  latestDetections = r.detections || [];
  drawOverlay(bmp, bmp.width, bmp.height, latestDetections);
  updateTelemetry(r);
  setStatus('Hoàn tất giám định ảnh tĩnh', true);
};
</script>
</body>
</html>
"""


def _decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid image bytes")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _predict_bytes(data: bytes, use_color_constancy: bool = True) -> dict[str, Any]:
    started = time.perf_counter()
    rgb = _decode(data)
    if use_color_constancy:
        rgb = correct_color_cast(rgb)
    clf = get_classifier()
    scene = recognize_scene(rgb, classifier=clf, min_confidence=0.42, max_candidates=16)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "width": scene["width"],
        "height": scene["height"],
        "classifier_loaded": clf is not None,
        "num_candidates": scene["num_candidates"],
        "detections": scene["detections"],
        "proposal_ms": scene["proposal_ms"],
        "classify_ms": scene["classify_ms"],
        "inference_ms": round(elapsed_ms, 2),
        "quality": measure_image_quality(rgb),
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return HTML


@app.get("/health")
async def health() -> dict[str, Any]:
    clf = get_classifier()
    return {
        "status": "ok",
        "service": "vietnamese-traffic-sign-tactical-server",
        "classifier_loaded": clf is not None,
        "num_classes": len(clf.class_names) if clf is not None else 0,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    color_constancy: bool = Query(True),
) -> dict[str, Any]:
    return _predict_bytes(await file.read(), use_color_constancy=color_constancy)


@app.websocket("/live")
async def live(websocket: WebSocket) -> None:
    use_cc = websocket.query_params.get("color_constancy", "1") != "0"
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            await websocket.send_text(json.dumps(_predict_bytes(data, use_color_constancy=use_cc), ensure_ascii=False))
    except WebSocketDisconnect:
        return


@app.post("/predict/yolo")
def predict_yolo(
    file: UploadFile = File(...),
    predictor: YOLOPredictor = Depends(get_yolo_predictor),
) -> dict[str, Any]:
    try:
        image = decode_image_bytes(file.file.read())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return predictor.predict_bgr(image, image_size=960)
