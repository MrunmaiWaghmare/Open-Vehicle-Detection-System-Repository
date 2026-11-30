
# Real-Time Vehicle Detection System

## Project Overview
This project detects vehicles in traffic videos using YOLOv8n ONNX and OpenCV.

The ONNX model is executed using ONNX Runtime on CPU. Detected vehicles are highlighted with bounding boxes and class labels.

## Technologies Used
- Python
- YOLOv8n ONNX
- ONNX Runtime
- OpenCV
- NumPy
- Streamlit

## Vehicle Classes
- Cars
- Motorcycles
- Buses
- Trucks

## Project Features
- Traffic video processing
- ONNX model inference
- Vehicle detection with bounding boxes
- Vehicle class labels
- Non-Maximum Suppression (NMS)
- Detection analytics
- Streamlit dashboard
- Processed video output

## Detection Results
- Total Frames Processed: 1268
- Total Box Detections: 2130
- Average Detections Per Frame: 1.68
- Video FPS: 29.97
- Video Duration: 42.31 seconds

Note: Box detections are detections across video frames. They do not represent unique vehicles.

## Project Files
- app.py - Streamlit dashboard
- onnx_video.py - ONNX video detection script
- onnx_test.py - Single-frame ONNX test
- vehicle_count.py - Experimental vehicle tracking script
- yolov8n.onnx - ONNX model
- Original_Traffic.avi - Input traffic video
- ONNX_Detected_Video.mp4 - Processed detection video
- ONNX_Detected_Video_H264.mp4 - H.264 processed video
- requirements.txt - Python dependencies

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run vehicle detection
```bash
python .venv/onnx_video.py
```

### 3. Run dashboard
```bash
python -m streamlit run app.py
```

## Current Limitations
- Unique vehicle tracking is not implemented.
- Live camera detection is not implemented.
- NVIDIA DeepStream integration is pending.
- Inference currently uses CPU.

## Future Improvements
- Multi-object vehicle tracking
- Unique vehicle counting
- Live camera integration
- NVIDIA DeepStream deployment on compatible hardware
