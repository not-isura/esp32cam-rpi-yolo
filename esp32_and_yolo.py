from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(__file__)


def ensure_dir(path: str) -> str:
	os.makedirs(path, exist_ok=True)
	return path


def next_index(directory: str, prefix: str, suffix: str = ".jpg") -> int:
	max_idx = -1
	if not os.path.isdir(directory):
		return 0
	for name in os.listdir(directory):
		if name.startswith(prefix) and name.endswith(suffix):
			idx_str = name[len(prefix):-len(suffix)]
			if idx_str.isdigit():
				max_idx = max(max_idx, int(idx_str))
	return max_idx + 1


@dataclass
class CameraConfig:
	stream_url: str = "http://pyrolert.local:81/stream"
	retries: int = 10
	retry_delay: float = 0.5
	resize: Optional[Tuple[int, int]] = None


@dataclass
class DetectorConfig:
	model_path: str
	confidence: float = 0.25


@dataclass
class StorageConfig:
	capture_dir: str = ensure_dir(os.path.join(BASE_DIR, "captures"))
	output_dir: str = ensure_dir(os.path.join(BASE_DIR, "output"))
	temp_dir: str = ensure_dir(os.path.join(BASE_DIR, "temp"))
	capture_prefix: str = "capture_"
	result_prefix: str = "result_"
	file_ext: str = ".jpg"

	def prepare(self) -> None:
		ensure_dir(self.capture_dir)
		ensure_dir(self.output_dir)
		ensure_dir(self.temp_dir)

	@property
	def temp_path(self) -> str:
		return os.path.join(self.temp_dir, "current.jpg")


class ESP32Camera:
	def __init__(self, config: CameraConfig) -> None:
		self.config = config

	def capture(self) -> Optional[cv2.typing.MatLike]:
		cap = cv2.VideoCapture(self.config.stream_url)
		if not cap.isOpened():
			raise RuntimeError(f"Cannot open stream {self.config.stream_url}")
		frame = None
		for _ in range(self.config.retries):
			ret, frame = cap.read()
			if ret:
				break
			time.sleep(self.config.retry_delay)
		cap.release()
		if frame is None:
			raise RuntimeError("Unable to capture frame from stream")
		if self.config.resize:
			frame = cv2.resize(frame, self.config.resize)
		return frame


class YOLODetector:
	def __init__(self, config: DetectorConfig) -> None:
		self.config = config
		self.model = YOLO(config.model_path, task="detect")

	def infer(self, image_path: str):
		return self.model(image_path, conf=self.config.confidence, verbose=False)[0]


def setup_camera(config: Optional[CameraConfig] = None) -> ESP32Camera:
	return ESP32Camera(config or CameraConfig())


def setup_detector(config: DetectorConfig) -> YOLODetector:
	return YOLODetector(config)


def capture_and_detect(
	camera: ESP32Camera,
	detector: YOLODetector,
	storage: Optional[StorageConfig] = None,
	*,
	save_files: bool = True,
	return_frames: bool = False,
	show: bool = False,
) -> Dict[str, Optional[str]]:
	storage = storage or StorageConfig()
	storage.prepare()

	frame = camera.capture()
	temp_path = storage.temp_path
	if not cv2.imwrite(temp_path, frame):
		raise RuntimeError(f"Failed to write temp frame to {temp_path}")

	capture_idx = next_index(storage.capture_dir, storage.capture_prefix, storage.file_ext)
	capture_name = f"{storage.capture_prefix}{capture_idx:05d}{storage.file_ext}"
	capture_path = os.path.join(storage.capture_dir, capture_name)
	if save_files:
		shutil.copyfile(temp_path, capture_path)

	result = detector.infer(temp_path)
	annotated = result.plot()
	result_name = f"{storage.result_prefix}{capture_idx:05d}{storage.file_ext}"
	result_path = os.path.join(storage.output_dir, result_name)
	if save_files and not cv2.imwrite(result_path, annotated):
		raise RuntimeError(f"Failed to write inference result to {result_path}")

	detections = int(result.boxes.shape[0]) if result.boxes is not None else 0

	if show:
		cv2.imshow("YOLO detection results", annotated)
		cv2.waitKey(1)

	payload: Dict[str, Optional[str]] = {
		"capture_idx": capture_idx,
		"temp_path": temp_path,
		"capture_path": capture_path if save_files else None,
		"result_path": result_path if save_files else None,
		"detections": detections,
	}

	if return_frames:
		payload["frame"] = frame
		payload["annotated_frame"] = annotated

	return payload


__all__ = [
	"CameraConfig",
	"DetectorConfig",
	"StorageConfig",
	"ESP32Camera",
	"YOLODetector",
	"setup_camera",
	"setup_detector",
	"capture_and_detect",
]
