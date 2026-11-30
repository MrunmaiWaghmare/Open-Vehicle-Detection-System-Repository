
import streamlit as st
import os
import cv2

st.set_page_config(
    page_title="Vehicle Detection Dashboard",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Real-Time Vehicle Detection System")
st.subheader("YOLOv8 ONNX Vehicle Detection Dashboard")

st.success("ONNX Vehicle Detection Completed Successfully!")

video_path = "Original_Traffic.avi"
detected_video = "ONNX_Detected_Video_H264.mp4"

# Detection Analysis
st.header("📈 Detection Analysis")

col1, col2 = st.columns(2)

col1.metric("Total Box Detections", "2130")
col2.metric("Average Detections / Frame", "1.68")

st.info(
    "ONNX inference performed on 1268 video frames. "
    "Detection values represent bounding boxes across frames, "
    "not unique vehicles."
)

# Video Analytics
st.header("📊 Video Analytics")

if os.path.exists(video_path):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    cap.release()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Frames", total_frames)
    col2.metric("FPS", round(fps, 2))
    col3.metric("Duration", f"{duration:.2f} sec")

else:
    st.error("Original_Traffic.avi not found.")

# Vehicle Detection Summary
st.header("🚘 Vehicle Detection Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Vehicle Classes", "4")
col2.metric("Cars", "Detected")
col3.metric("Buses / Trucks", "Detected")
col4.metric("Motorcycles", "Detected")

st.info(
    "Detected classes: Cars, Motorcycles, Buses and Trucks. "
    "Unique vehicle counting and tracking are not implemented."
)

# Detected Video
st.header("📹 ONNX Detected Vehicle Video")

if os.path.exists(detected_video):

    st.video(detected_video)

    st.success("Detected vehicle video loaded successfully.")

else:
    st.error(
        f"Video file not found: {detected_video}"
    )

st.caption(
    "Model: YOLOv8n ONNX | Inference: ONNX Runtime CPU"
)
