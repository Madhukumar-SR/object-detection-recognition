from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from ultralytics import YOLO

app = FastAPI(title="VisionScope Python inference")
lock = Lock()
model = None

@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))

@app.get("/healthz")
def health():
    return {"status": "ok"}

@app.post("/api/detect")
async def detect(request: Request, confidence: float = 0.5):
    if not 0.2 <= confidence <= 0.9:
        raise HTTPException(422, "Invalid confidence")
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > 1000000:
            raise HTTPException(413, "Frame exceeds 1 MB")
    if not raw or not raw.startswith(b"\xff\xd8"):
        raise HTTPException(422, "JPEG frame required")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(infer, bytes(raw), confidence)

def infer(raw, confidence):
    global model
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0]*frame.shape[1] > 2073600:
        raise HTTPException(422, "Invalid frame dimensions")
    with lock:
        if model is None:
            model = YOLO("yolov8n.pt")
        result = model.predict(frame, conf=confidence, imgsz=640, device="cpu", max_det=100, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x,y,r,b = box.xyxy[0].tolist()
            detections.append({"class":result.names[int(box.cls.item())],"score":float(box.conf.item()),"bbox":[x,y,r-x,b-y]})
    return {"detections":detections}
