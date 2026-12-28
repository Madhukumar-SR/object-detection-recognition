from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
import onnxruntime as ort
import os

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
            model = ort.InferenceSession("yolov8n.onnx", providers=["CPUExecutionProvider"])
        h,w=frame.shape[:2]
        scale=min(640/w,480/h)
        rw,rh=round(w*scale),round(h*scale)
        left,top=(640-rw)//2,(480-rh)//2
        padded=np.full((480,640,3),114,np.uint8)
        padded[top:top+rh,left:left+rw]=cv2.resize(frame,(rw,rh))
        tensor=cv2.cvtColor(padded,cv2.COLOR_BGR2RGB).transpose(2,0,1)[None].astype(np.float32)/255
        pred=model.run(None,{model.get_inputs()[0].name:tensor})[0][0].T
        labels="person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush".split(",")
        detections=[]
        for row in pred:
            k=int(np.argmax(row[4:]))
            score=float(row[4+k])
            if score<confidence: continue
            x,y,bw,bh=map(float,row[:4])
            x1=max(0,(x-bw/2-left)/scale); y1=max(0,(y-bh/2-top)/scale)
            x2=min(w,(x+bw/2-left)/scale); y2=min(h,(y+bh/2-top)/scale)
            if x2>x1 and y2>y1: detections.append({"class":labels[k],"score":score,"bbox":[x1,y1,x2-x1,y2-y1]})
        kept=[]
        for label in labels:
            group=[d for d in detections if d["class"]==label]
            if not group: continue
            ids=cv2.dnn.NMSBoxes([d["bbox"] for d in group],[d["score"] for d in group],confidence,0.45)
            kept.extend(group[int(i)] for i in np.array(ids).flatten())
    return {"detections":sorted(kept,key=lambda d:d["score"],reverse=True)[:100]}
