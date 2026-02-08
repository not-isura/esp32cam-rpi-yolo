import cv2

# Replace with your ESP32-CAM stream URL
stream_url = "http://pyrolert.local:81/stream"  

# Open video capture
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Cannot open stream")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        continue

    # Display the frame
    cv2.imshow("ESP32-CAM Stream", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()