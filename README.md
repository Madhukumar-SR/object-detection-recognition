# VisionScope — Real-Time Object Detection and Recognition

## Live demo

[Open live demo ↗](https://vision-ai-object-detection-mlu1.onrender.com)

Real-time camera-only object detection with YOLOv8n and ONNX Runtime Web. Supports front/rear camera switching, confidence filtering, class-aware NMS, live object counts and inference FPS. Run `npm start` and open http://localhost:3000. Camera requires HTTPS or localhost and browser permission. Internet is required for runtime and model downloads. Pretrained COCO weights, not custom training or facial identification. Model source: https://huggingface.co/unileon-robotics/YOLO8-ONNX ; upstream https://github.com/ultralytics/ultralytics (review AGPL obligations).

## OpenCV integration
OpenCV.js 4.10 handles RGBA-to-RGB conversion, resizing and letterbox padding to 640×480 before ONNX inference. Mat allocations are released after each frame. OpenCV.js is loaded from the official documentation CDN.
## VisionScope workspace
Live class distribution, processed frame counter, inference pipeline latency, confidence threshold, bounding-box CSV export and responsive dark interface. Camera frames remain on-device. The frame count is not a unique object count; latency includes preprocessing, inference and rendering. The Node server serves the UI and `/api/status`; inference is JavaScript/WebAssembly, not a Python backend.
