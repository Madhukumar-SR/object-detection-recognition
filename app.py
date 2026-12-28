from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from ultralytics import YOLO
import cv2, numpy as np, asyncio
from pathlib import Path
app=FastAPI()
@app.get('/')
def home(): return FileResponse(Path(__file__).with_name('index.html'))
@app.get('/healthz')
def health(): return {'ok':True}
@app.websocket('/track')
async def track(ws:WebSocket):
    await ws.accept()
    model=await asyncio.to_thread(YOLO,'yolov8n.pt')
    try:
        while True:
            raw=await ws.receive_bytes()
            if len(raw)>2000000: continue
            frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if frame is None: continue
            result=(await asyncio.to_thread(model.track,frame,persist=True,tracker='bytetrack.yaml',verbose=False,imgsz=640,conf=.3))[0]
            h,w=frame.shape[:2]; objects=[]
            for b in result.boxes:
                if b.id is None: continue
                x,y,X,Y=b.xyxy[0].tolist(); cls=int(b.cls.item())
                objects.append(dict(id=int(b.id.item()),label=result.names[cls],box=[x/w,y/h,X/w,Y/h],confidence=float(b.conf.item())))
            await ws.send_json(objects)
    except WebSocketDisconnect: pass
