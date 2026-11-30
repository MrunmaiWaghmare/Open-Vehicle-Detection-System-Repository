import cv2

video_path = "Detected_Vehicles_H264.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

ret, frame = cap.read()

if not ret:
    print("Error: Cannot read video")
    cap.release()
    exit()

scale = 0.6
display_frame = cv2.resize(frame, None, fx=scale, fy=scale)

print("Select one vehicle using mouse.")
print("Press ENTER after selection.")

bbox = cv2.selectROI(
    "Select Vehicle",
    display_frame,
    False
)

cv2.destroyAllWindows()

if bbox[2] == 0 or bbox[3] == 0:
    print("No vehicle selected.")
    cap.release()
    exit()

bbox = tuple(int(value / scale) for value in bbox)

tracker = cv2.legacy.TrackerCSRT_create()
tracker.init(frame, bbox)

frame_number = 1
successful_frames = 0
lost_frames = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    success, bbox = tracker.update(frame)

    if success:

        successful_frames += 1

        x, y, w, h = [int(v) for v in bbox]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            "Vehicle ID: 1",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        lost_frames += 1

        cv2.putText(
            frame,
            "Tracking Lost",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    status = "True" if success else "False"

    cv2.putText(
        frame,
        "Tracking Status: " + status,
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("Vehicle Tracking", frame)

    frame_number += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nTRACKING COMPLETED")
print("Frames Processed:", frame_number)
print("Successful Tracking Frames:", successful_frames)
print("Lost Tracking Frames:", lost_frames)