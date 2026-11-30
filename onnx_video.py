
import cv2
import numpy as np
import onnxruntime as ort

# Load YOLOv8 ONNX model
session = ort.InferenceSession(
    "yolov8n.onnx",
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# Input and output video
video_path = "Original_Traffic.avi"
output_path = "ONNX_Detected_Video.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open input video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    output_path, fourcc, fps, (width, height)
)

vehicle_names = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

frame_count = 0
total_detections = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Preprocess frame
    resized = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    input_data = rgb.astype(np.float32) / 255.0
    input_data = np.transpose(input_data, (2, 0, 1))
    input_data = np.expand_dims(input_data, axis=0)

    # ONNX inference
    output = session.run(
        None, {input_name: input_data}
    )[0]

    predictions = output[0].T

    boxes = []
    scores = []
    class_ids = []

    for prediction in predictions:

        class_scores = prediction[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if class_id not in vehicle_names or confidence < 0.15:
            continue

        cx, cy, w, h = prediction[:4]

        x = int((cx - w / 2) * width / 640)
        y = int((cy - h / 2) * height / 480)
        box_w = int(w * width / 640)
        box_h = int(h * height / 480)

        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        box_w = max(0, min(box_w, width - x))
        box_h = max(0, min(box_h, height - y))

        if box_w == 0 or box_h == 0:
            continue

        boxes.append([x, y, box_w, box_h])
        scores.append(confidence)
        class_ids.append(class_id)

    # Remove duplicate overlapping boxes
    indices = cv2.dnn.NMSBoxes(
        boxes, scores, 0.15, 0.45
    )

    if len(indices) > 0:

        for index in np.array(indices).flatten():

            x, y, w, h = boxes[index]
            class_id = class_ids[index]
            confidence = scores[index]

            label = (
                f"{vehicle_names[class_id]} "
                f"{confidence:.2f}"
            )

            cv2.rectangle(
                frame, (x, y), (x + w, y + h),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, label, (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            total_detections += 1

    frame_count += 1
    writer.write(frame)

    if frame_count % 100 == 0:
        print(
            "Processed frames:",
            frame_count, "/", total_frames
        )

cap.release()
writer.release()

print("\nVIDEO PROCESSING COMPLETED!")
print("Total frames processed:", frame_count)
print("Total box detections:", total_detections)
print("Output video:", output_path)
