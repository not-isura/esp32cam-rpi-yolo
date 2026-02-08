import math
import os
import time

import cv2

# Replace with your ESP32-CAM stream URL
stream_url = "http://pyrolert.local:81/stream"  

# Open video capture
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Cannot open stream")
    exit()

capture_dir = os.path.join(os.path.dirname(__file__), "captures")
os.makedirs(capture_dir, exist_ok=True)
capture_interval = 10  # seconds
last_capture_time = time.time()
existing_indices = []
for name in os.listdir(capture_dir):
    if name.startswith("capture_") and name.endswith(".jpg"):
        index_part = name[len("capture_"):-4]
        if index_part.isdigit():
            existing_indices.append(int(index_part))

frame_idx = (max(existing_indices) + 1) if existing_indices else 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        continue

    now = time.time()
    seconds_remaining = max(0, capture_interval - (now - last_capture_time))
    display_frame = frame.copy()
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    cv2.putText(
        display_frame,
        timestamp,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    countdown_text = f"Next capture in {int(math.ceil(seconds_remaining))}s"
    cv2.putText(
        display_frame,
        countdown_text,
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Display the frame
    cv2.imshow("ESP32-CAM Stream", display_frame)

    if now - last_capture_time >= capture_interval:
        filename = f"capture_{frame_idx:05d}.jpg"
        filepath = os.path.join(capture_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"Saved frame to {filepath}")
        last_capture_time = now
        frame_idx += 1

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()