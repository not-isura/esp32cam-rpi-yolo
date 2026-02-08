import argparse
import os
import shutil
import sys
import time

import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(__file__)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def next_index(directory, prefix, suffix=".jpg"):
    max_idx = -1
    for name in os.listdir(directory):
        if name.startswith(prefix) and name.endswith(suffix):
            idx_str = name[len(prefix):-len(suffix)]
            if idx_str.isdigit():
                max_idx = max(max_idx, int(idx_str))
    return max_idx + 1


def capture_frame(stream_url, retries=10, delay=0.5):
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print(f"Error: Cannot open stream {stream_url}")
        return None
    frame = None
    for _ in range(retries):
        ret, frame = cap.read()
        if ret:
            break
        time.sleep(delay)
    cap.release()
    if frame is None:
        print("Error: Unable to capture frame from stream")
    return frame


def run_inference(model, image_path, confidence):
    return model(image_path, conf=confidence, verbose=False)[0]


def parse_args():
    parser = argparse.ArgumentParser(description="Capture ESP32 frame and run YOLO inference once.")
    parser.add_argument("--model", required=True, help="Path to YOLO model weights.")
    parser.add_argument("--stream-url", default="http://pyrolert.local:81/stream", help="ESP32 stream URL.")
    parser.add_argument("--capture-dir", default=os.path.join(BASE_DIR, "captures"), help="Directory for archived captures.")
    parser.add_argument("--output-dir", default=os.path.join(BASE_DIR, "output"), help="Directory for inference results.")
    parser.add_argument("--temp-dir", default=os.path.join(BASE_DIR, "temp"), help="Directory for temp frame storage.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--show", action="store_true", help="Display annotated inference window.")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        yolo_model = YOLO(args.model, task="detect")
    except Exception as exc:
        print(f"Error: Failed to load YOLO model {args.model}: {exc}")
        sys.exit(1)
        
    while True:

        capture_dir = ensure_dir(args.capture_dir)
        output_dir = ensure_dir(args.output_dir)
        temp_dir = ensure_dir(args.temp_dir)
        temp_path = os.path.join(temp_dir, "current.jpg")

        frame = capture_frame(args.stream_url)
        frame = cv2.resize(frame,(320,320))

        if frame is None:
            sys.exit(1)

        if not cv2.imwrite(temp_path, frame):
            print(f"Error: Failed to save temp frame to {temp_path}")
            sys.exit(1)
        print(f"Saved temp frame to {temp_path}")

        capture_idx = next_index(capture_dir, "capture_")
        capture_name = f"capture_{capture_idx:05d}.jpg"
        capture_path = os.path.join(capture_dir, capture_name)
        shutil.copyfile(temp_path, capture_path)
        print(f"Archived frame at {capture_path}")

        result = run_inference(yolo_model, temp_path, args.confidence)
        annotated = result.plot()
        result_name = f"result_{capture_idx:05d}.jpg"
        result_path = os.path.join(output_dir, result_name)
        if not cv2.imwrite(result_path, annotated):
            print(f"Error: Failed to save inference result to {result_path}")
            sys.exit(1)
        detections = int(result.boxes.shape[0]) if result.boxes is not None else 0
        print(f"Saved detection result to {result_path} ({detections} objects)")

        if args.show:
            cv2.imshow("YOLO detection results", annotated)
            print("Close the window or press any key to continue...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
