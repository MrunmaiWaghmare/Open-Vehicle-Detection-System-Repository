
import cv2
import numpy as np
import onnxruntime as ort

# Load model
session = ort.InferenceSession(
    "yolov8n.onnx",
    providers=["CPUExecutionProvider"]
)

# Read video frame
cap = cv2.VideoCapture("Original_Traffic.avi")
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not read video")
    exit()

original_h, original_w = frame.shape[:2]

# Preprocess
resized = cv2.resize(frame, (640, 480))
rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

input_data = rgb.astype(np.float32) / 255.0
input_data = np.transpose(input_data, (2, 0, 1))
input_data = np.expand_dims(input_data, axis=0)

# Inference
input_name = session.get_inputs()[0].name
output = session.run(None, {input_name: input_data})[0]

predictions = output[0].T

print("Maximum confidence:", np.max(predictions[:, 4:]))
print("Output shape:", predictions.shape)

vehicle_names = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

detections = 0

# Detect vehicles
for prediction in predictions:

    scores = prediction[4:]
    class_id = int(np.argmax(scores))
    confidence = float(scores[class_id])

    if class_id not in vehicle_names or confidence < 0.15:
        continue

    cx, cy, w, h = prediction[:4]

    x1 = int((cx - w / 2) * original_w / 640)
    y1 = int((cy - h / 2) * original_h / 480)
    x2 = int((cx + w / 2) * original_w / 640)
    y2 = int((cy + h / 2) * original_h / 480)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"{vehicle_names[class_id]} {confidence:.2f}",
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    detections += 1

cv2.imwrite("ONNX_Test_Result.jpg", frame)

print("ONNX inference completed!")
print("Vehicle detections in first frame:", detections)
print("Saved: ONNX_Test_Result.jpg")
