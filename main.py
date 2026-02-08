"""Example entry point that polls sensors and triggers the ESP32 + YOLO pipeline."""

import time
from pathlib import Path

from esp32_and_yolo import (
	CameraConfig,
	DetectorConfig,
	StorageConfig,
	capture_and_detect,
	setup_camera,
	setup_detector,
)


MODEL_PATH = Path("yolo11s_ncnn_model")
CAPTURE_INTERVAL_SEC = 5


def main() -> None:
	camera = setup_camera(CameraConfig(resize=(640, 640)))
	detector = setup_detector(DetectorConfig(model_path=str(MODEL_PATH), confidence=0.3))
	storage = StorageConfig()

	try:
		while True:
			result = capture_and_detect(
				camera,
				detector,
				storage,
				save_files=True,
				return_frames=False,
				show=True,
			)
			print(
				f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
				f"capture={result['capture_path']} detections={result['detections']}"
			)
			time.sleep(CAPTURE_INTERVAL_SEC)
	except KeyboardInterrupt:
		print("Stopping capture loop")


if __name__ == "__main__":
	main()
