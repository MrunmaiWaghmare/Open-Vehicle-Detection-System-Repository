# Real-Time Vehicle Detection System

## Project Overview
The Real-Time Vehicle Detection System is a computer vision project that detects vehicles in traffic videos and through a live webcam.

It uses a YOLOv8n ONNX model with ONNX Runtime for CPU-based inference. OpenCV is used for video processing and vehicle detection visualization. A Streamlit dashboard displays detection analytics and the processed video.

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
- YOLOv8n ONNX model inference
- Vehicle detection with bounding boxes and class labels
- Non-Maximum Suppression (NMS)
- Detection analytics
- Streamlit dashboard
- Processed video output
- Live webcam vehicle detection
- Basic centroid-based tracking with approximate tracking IDs

## Detection Results
The following results were obtained from the sample traffic video:

- Total Frames Processed: 1268
- Total Box Detections: 2130
- Average Detections Per Frame: 1.68
- Video FPS: 29.97
- Video Duration: 42.31 seconds

**Note:** Box detections are detections across video frames. They do not represent the number of unique vehicles.

## Project Files
- `app.py` - Streamlit dashboard
- `live_camera.py` - Live webcam vehicle detection and basic tracking
- `onnx_video.py` - ONNX-based traffic video processing
- `onnx_test.py` - Single-frame ONNX model test
- `vehicle_count.py` - Experimental vehicle counting script
- `yolov8n.onnx` - ONNX model
- `detection_sample.jpg` - Sample detection image
- `ONNX_Test_Result.jpg` - ONNX test result image
- `Dashboard_Screenshot.png` - Dashboard screenshots
- `requirements.txt` - Python dependencies

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/MrunmaiWaghmare/Open-Vehicle-Detection-System-Repository.git
cd Open-Vehicle-Detection-System-Repository
```

### 2. Create a virtual environment
```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

## How to Run

### 1. Run traffic video detection
Make sure the input traffic video is available in the project folder with the filename expected by `onnx_video.py`.

```bash
python onnx_video.py
```

### 2. Run the Streamlit dashboard
```bash
python -m streamlit run app.py
```

### 3. Run live webcam detection
```bash
python live_camera.py
```

A working webcam is required for live detection.

## Current Limitations
- Inference currently runs on the CPU using ONNX Runtime.
- The live tracking implementation uses a basic centroid-based approach. Tracking IDs are approximate and may change.
- NVIDIA DeepStream integration has not yet been implemented. It requires compatible NVIDIA hardware and software.
- The sample traffic video is not included in this repository and must be provided separately.

## Future Improvements
- More accurate multi-object tracking
- Improved unique vehicle counting
- NVIDIA DeepStream integration on compatible hardware
- GPU-accelerated inference
- Enhanced dashboard analytics

## Author
Mrunmai Waghmare
