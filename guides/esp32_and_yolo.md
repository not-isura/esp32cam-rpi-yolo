# ESP32 Camera + YOLO Helper Library

This guide explains how `esp32_and_yolo.py` is structured and how to integrate it into other code. Use it as a quick reference when wiring the module into different runtimes (scripts, services, schedulers, etc.).

## Architecture Overview

The module wraps three responsibilities into separate helper classes so their lifecycles stay isolated:

1. **`ESP32Camera`** – handles talking to the ESP32-CAM HTTP stream and returning NumPy frames.
2. **`YOLODetector`** – loads a YOLO model once and executes inference on demand.
3. **`StorageConfig`** – keeps track of directory locations and file naming for temp snapshots, archived captures, and inference results.

Coordinating logic lives in the `capture_and_detect()` helper, which stitches these pieces together into a single capture ➜ archive ➜ inference ➜ results flow.

```
ESP32Camera.capture()  -> raw frame
 temp/current.jpg      -> YOLODetector.infer()
 captures/capture_XXXXX.jpg
 output/result_XXXXX.jpg
```

## Configuration Dataclasses

### `CameraConfig`

| Field        | Description                                       |
| ------------ | ------------------------------------------------- |
| `stream_url` | ESP32 stream endpoint (default: `http://pyrolert.local:81/stream`). |
| `retries` + `retry_delay` | Controls how many times to retry grabbing a frame. |
| `resize`     | Optional `(width, height)` tuple for `cv2.resize`. Leave `None` to keep native resolution. |

### `DetectorConfig`

| Field        | Description |
| ------------ | ----------- |
| `model_path` | Filesystem path to YOLO weights (required). |
| `confidence` | Detection confidence threshold passed to the Ultralytics runtime. |

### `StorageConfig`

- Default directories live under the repo root (`captures/`, `output/`, `temp/`).
- `prepare()` ensures directories exist before any file writes.
- `next_index()` scans existing filenames and returns the next sequential index so restarts append instead of overwriting.

## Core Helpers

- `setup_camera(config=None)` returns an `ESP32Camera`. Pass a custom `CameraConfig` for alternate URLs or resize settings.
- `setup_detector(config)` loads YOLO once via Ultralytics’ API and returns a `YOLODetector`. Loading happens during construction, so reuse this object instead of recreating it.
- `capture_and_detect(camera, detector, storage=None, *, save_files=True, return_frames=False, show=False)`
  - Captures a frame, saves a temp JPEG, archives a numbered copy, runs YOLO, and saves the annotated output.
  - Returns a dict containing `capture_idx`, paths for temp/capture/result files, detection counts, and (optionally) the raw/annotated frames.
  - `save_files=False` lets you skip disk persistence if you only need in-memory results.
  - `return_frames=True` includes the NumPy arrays in the returned dict for downstream processing.
  - `show=True` quickly previews the annotated frame in an OpenCV window.

## Example Usage

Snippets below mirror `main.py` and demonstrate the intended workflow.

```python
from pathlib import Path
import time

from esp32_and_yolo import (
    CameraConfig,
    DetectorConfig,
    StorageConfig,
    setup_camera,
    setup_detector,
    capture_and_detect,
)

MODEL = Path("runs/detect/train/weights/best.pt")

camera = setup_camera(CameraConfig(resize=(320, 320)))
detector = setup_detector(DetectorConfig(model_path=str(MODEL), confidence=0.3))
storage = StorageConfig()

while True:
    result = capture_and_detect(camera, detector, storage)
    print(result["capture_path"], result["result_path"], result["detections"])
    time.sleep(30)
```

## Gotchas & Tips

- Always reuse the detector instance; reloading YOLO for each frame adds seconds of latency and extra GPU/CPU churn.
- If the ESP32 stream occasionally drops frames, increase `CameraConfig.retries` or `retry_delay`.
- When piping frames elsewhere (MQTT, cloud storage, etc.), switch `save_files=False`, `return_frames=True`, and handle uploads in the caller.
- `capture_and_detect()` currently writes annotated results synchronously; for higher throughput, call it inside a worker thread or async task so other sensor loops stay responsive.

Keep this document handy when you revisit the pipeline or onboard a new entry point that uses the library.
