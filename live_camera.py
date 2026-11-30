
import cv2
import numpy as np
import onnxruntime as ort
import math

# Load ONNX model
session = ort.InferenceSession(
    "yolov8n.onnx",
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

vehicle_names = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Simple vehicle tracker
tracks = {}
next_id = 1
unique_count = 0
MAX_DISTANCE = 60
MAX_MISSING = 15

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not available")
    exit()

print("Live Vehicle Tracking Started!")
print("Press Q to stop.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    resized = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    input_data = rgb.astype(np.float32) / 255.0
    input_data = np.transpose(input_data, (2, 0, 1))
    input_data = np.expand_dims(input_data, axis=0)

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

        if box_w <= 0 or box_h <= 0:
            continue

        boxes.append([x, y, box_w, box_h])
        scores.append(confidence)
        class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(
        boxes, scores, 0.15, 0.45
    )

    detections = []

    if len(indices) > 0:
        for index in np.array(indices).flatten():

            x, y, w, h = boxes[index]
            class_id = class_ids[index]

            center = (x + w // 2, y + h // 2)

            detections.append({
                "center": center,
                "box": (x, y, w, h),
                "class_id": class_id,
                "matched": False
            })

    # Update existing tracks
    for track_id in list(tracks.keys()):
        tracks[track_id]["missing"] += 1

    for detection in detections:

        best_id = None
        best_distance = MAX_DISTANCE

        for track_id, track in tracks.items():

            if track["matched"]:
                continue

            if track["class_id"] != detection["class_id"]:
                continue

            old_center = track["center"]
            new_center = detection["center"]

            distance = math.dist(old_center, new_center)

            if distance < best_distance:
                best_distance = distance
                best_id = track_id

        if best_id is not None:

            tracks[best_id]["center"] = detection["center"]
            tracks[best_id]["box"] = detection["box"]
            tracks[best_id]["missing"] = 0
            tracks[best_id]["matched"] = True

        else:

            tracks[next_id] = {
                "center": detection["center"],
                "box": detection["box"],
                "class_id": detection["class_id"],
                "missing": 0,
                "matched": True
            }

            next_id += 1
            unique_count += 1

    # Remove tracks missing for too long
    for track_id in list(tracks.keys()):

        if tracks[track_id]["missing"] > MAX_MISSING:
            del tracks[track_id]

    # Draw tracked vehicles
    for track_id, track in tracks.items():

        if track["missing"] > 0:
            continue

        x, y, w, h = track["box"]
        class_name = vehicle_names[track["class_id"]]

        label = f"ID {track_id} - {class_name}"

        cv2.rectangle(
            frame, (x, y), (x + w, y + h),
            (0, 255, 0), 2
        )

        cv2.putText(
            frame, label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

    # Display analytics
    cv2.putText(
        frame,
        f"Unique Vehicles: {unique_count}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

    cv2.imshow("Vehicle Tracking and Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking stopped.")
print("Approximate unique vehicle tracks:", unique_count)
