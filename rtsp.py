#!/usr/bin/env python3
"""Low-latency RTSP licence plate pipeline with staged processing.

This script improves on the legacy `rtsp_plate_pipeline.py` by splitting the work
into three asynchronous stages:

1. Frame ingestion (producer thread) keeps reading from the RTSP socket and
   pushes frames into a bounded queue while shedding frames when the detector is
   busy, avoiding unbounded latency build-up.
2. Detection & tracking (main thread) pulls frames from the queue, runs the
   YOLOv11 model on the GPU, maintains lightweight IOU-based tracks, and decides
   when to trigger OCR for a track.
3. OCR (worker thread) consumes cropped plate images in-memory and returns text
   results without hitting the filesystem for intermediate crops        if track.ocr_attempts >= CONFIG.MAX_OCR_ATTEMPTS:
            rejection_stats["ocr_failed"] += 1
            if CONFIG.VERBOSE or args.debug:
                texts = ", ".join(text for text, _ in track.ocr_results) or "<none>"
                print(
                    f"[reject] track={track.tracker_id:04d} reason='OCR failed' attempts={track.ocr_attempts} texts=[{texts}]"
                )
        return
    if track.ocr_confidence is not None and track.ocr_confidence < CONFIG.MIN_OCR_CONFIDENCE:ommitted plates are written to disk, keeping IO minimal even under heavy
load.
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import signal
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from difflib import SequenceMatcher

try:
    from ultralytics import YOLO  # type: ignore
except ModuleNotFoundError as exc:
    raise SystemExit("[error] Missing dependency: install 'ultralytics'.") from exc

try:
    from fast_plate_ocr import LicensePlateRecognizer
except ModuleNotFoundError as exc:
    raise SystemExit(
        "[error] Missing dependency: install fast-plate-ocr, e.g. \n"
        "    pip install fast-plate-ocr[onnx]'"
    ) from exc

try:
    import torch
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION BLOCK - Edit these values to customize behavior
# ═══════════════════════════════════════════════════════════════════════════

class Config:
    """Centralized configuration for the license plate detection pipeline."""
    
    # --- Model & Detection Settings ---
    DETECTOR_WEIGHTS = Path("detector_weights/license-plate-finetune-v1x.pt")
    DETECTION_CONFIDENCE = 0.6          # YOLO detection confidence threshold
    MIN_DETECTION_CONF_FOR_OCR = 0.6   # Minimum confidence to process for OCR
    MIN_PLATE_AREA = 35 * 20            # Minimum pixel area for valid plates
    DEVICE = "auto"                     # Device: auto/cpu/cuda/mps
    
    # --- OCR Settings ---
    OCR_MODEL = "cct-xs-v1-global-model"
    OCR_PROVIDERS = None                # None=auto, or list like ["CUDAExecutionProvider", "CPUExecutionProvider"]
    MIN_OCR_CHARS = 5                   # Minimum characters in valid OCR result
    MIN_OCR_CONFIDENCE = 0.55           # Minimum OCR confidence to accept result
    MAX_OCR_ATTEMPTS = 3                # Max OCR attempts per track
    OCR_WORKERS = 2                     # Number of parallel OCR worker threads
    OCR_TASK_QUEUE_SIZE = 32            # Max OCR tasks buffered
    
    # --- Tracking Settings ---
    MIN_TRACK_FRAMES = 1                # Minimum frames before triggering OCR
    IOU_THRESHOLD = 0.1                 # IOU threshold for track matching
    MAX_TRACK_GAP = 20                  # Max frames gap before track is considered stale
    
    # --- Frame Processing Settings ---
    FRAME_STRIDE =5                    # Process every Nth frame (1=all frames)
    FRAME_QUEUE_SIZE = 100               # Max frames buffered in queue
    FRAME_QUEUE_TIMEOUT = 0.15          # Timeout for frame queue operations
    DROP_OLDEST_FRAME = False           # Drop oldest frame when queue full
    
    # --- RTSP/Streaming Settings ---
    USE_GSTREAMER = True               # Use GStreamer pipeline for RTSP
    GSTREAMER_LATENCY = 200             # GStreamer latency in milliseconds
    
    # --- Output Settings ---
    OUTPUT_DIR = Path("output/rtsp")
    MAX_PLATES = 0                      # Stop after N plates (0=unlimited)
    DUPLICATE_TIME_THRESHOLD = 20.0     # Seconds before same plate allowed again
    SKIP_VALIDATION = False             # Skip Swiss plate format validation
    VERBOSE = False                     # Verbose logging
    
    # --- Internal Timeouts ---
    OCR_QUEUE_TIMEOUT = 1.5            # Timeout for OCR queue operations

# Create global config instance
CONFIG = Config()


_GSTREAMER_SUPPORTED: Optional[bool] = None


def opencv_supports_gstreamer() -> bool:
    """Return True if the current OpenCV build has GStreamer support."""
    global _GSTREAMER_SUPPORTED
    if _GSTREAMER_SUPPORTED is None:
        try:
            build_info = cv2.getBuildInformation()
        except Exception:
            _GSTREAMER_SUPPORTED = False
        else:
            _GSTREAMER_SUPPORTED = "GStreamer:                   YES" in build_info
    return bool(_GSTREAMER_SUPPORTED)

# ═══════════════════════════════════════════════════════════════════════════
# END CONFIGURATION BLOCK
# ═══════════════════════════════════════════════════════════════════════════

SWISS_CANTONS = {
    "AG",
    "AI",
    "AR",
    "BE",
    "BL",
    "BS",
    "FR",
    "GE",
    "GL",
    "GR",
    "JU",
    "LU",
    "NE",
    "NW",
    "OW",
    "SG",
    "SH",
    "SO",
    "SZ",
    "TG",
    "TI",
    "UR",
    "VD",
    "VS",
    "ZG",
    "ZH",
}

# --- Data containers -------------------------------------------------------


@dataclass
class FramePacket:
    frame_index: int
    timestamp: float
    image: np.ndarray


@dataclass
class PlateRecord:
    plate_id: str
    text: str
    ocr_confidence: Optional[float]
    detection_confidence: float
    frame_index: int
    timestamp: float
    crop_path: Path


@dataclass
class PendingTrack:
    tracker_id: int
    first_seen_frame: int
    last_seen_frame: int
    last_seen_timestamp: float
    best_confidence: float
    best_bbox: Tuple[int, int, int, int]
    current_bbox: Tuple[int, int, int, int]
    frames_seen: int = 0
    best_crop: Optional[np.ndarray] = None
    best_frame: Optional[np.ndarray] = None
    best_frame_index: Optional[int] = None
    ocr_attempts: int = 0
    ocr_in_flight: bool = False
    ocr_results: List[Tuple[str, Optional[float]]] = field(default_factory=list)
    ocr_text: str = ""
    ocr_confidence: Optional[float] = None
    committed: bool = False


@dataclass
class OCRTask:
    tracker_id: int
    frame_index: int
    timestamp: float
    crop_bgr: np.ndarray


@dataclass
class OCRResult:
    tracker_id: int
    frame_index: int
    timestamp: float
    text: str
    confidence: Optional[float]


# --- Utility functions -----------------------------------------------------


def sanitise_text(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[^0-9A-Za-z]", "", text)


def bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0
    area_a = bbox_area(box_a)
    area_b = bbox_area(box_b)
    union = area_a + area_b - inter_area
    return inter_area / union if union else 0.0


def is_valid_swiss_plate(text: str, strict_canton: bool = True) -> bool:
    if not text or len(text) < 5:
        return False
    clean = text.replace(" ", "").upper()
    if not (len(clean) >= 5 and clean[:2].isalpha()):
        return False
    canton_code = clean[:2]
    if strict_canton and canton_code not in SWISS_CANTONS:
        return False
    remaining = clean[2:]
    digit_count = sum(c.isdigit() for c in remaining)
    if digit_count < 3 or digit_count > 6:
        return False
    if len(remaining) - digit_count > 1:
        return False
    return True


def vote_best_ocr_result(results: Iterable[Tuple[str, Optional[float]]]) -> Tuple[str, Optional[float]]:
    valid = [(text, conf) for text, conf in results if text and len(text) >= CONFIG.MIN_OCR_CHARS]
    if not valid:
        return "", None
    counts = Counter(text for text, _ in valid)
    most_common = counts.most_common(1)[0]
    if most_common[1] > 1:
        best_candidates = [(text, conf) for text, conf in valid if text == most_common[0]]
        return max(best_candidates, key=lambda item: item[1] or 0.0)
    return max(valid, key=lambda item: item[1] or 0.0)


def is_duplicate_text(candidate: str, records: List[PlateRecord], current_timestamp: float, min_time_diff: float) -> Tuple[bool, Optional[float]]:
    if not candidate:
        return False, None
    for record in records:
        if not record.text:
            continue
        if candidate == record.text:
            same = True
        else:
            similarity = SequenceMatcher(None, candidate, record.text).ratio()
            same = similarity >= 0.90
        if same:
            delta = abs(current_timestamp - record.timestamp)
            if delta < min_time_diff:
                return True, delta
    return False, None


def parse_ocr_payload(payload) -> Tuple[str, Optional[float]]:
    if payload is None:
        return "", None
    if isinstance(payload, str):
        return sanitise_text(payload.strip()), None
    if isinstance(payload, dict):
        text_val = ""
        for key in ("text", "prediction", "plate", "license_plate", "characters"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                text_val = value.strip()
                break
        score_val: Optional[float] = None
        for key in ("score", "confidence", "prob", "probability"):
            value = payload.get(key)
            if isinstance(value, (int, float)):
                score_val = float(value)
                break
        return sanitise_text(text_val), score_val
    if isinstance(payload, (list, tuple)):
        for entry in payload:
            text_val, score_val = parse_ocr_payload(entry)
            if text_val:
                return text_val, score_val
        return "", None
    if hasattr(payload, "text") and isinstance(getattr(payload, "text"), str):
        text_val = getattr(payload, "text").strip()
        score_val = None
        if hasattr(payload, "score") and isinstance(getattr(payload, "score"), (int, float)):
            score_val = float(getattr(payload, "score"))
        return sanitise_text(text_val), score_val
    return sanitise_text(str(payload)), None


# --- OCR worker ------------------------------------------------------------


class OcrWorker(threading.Thread):
    """Dedicated OCR worker thread processing crops from a queue."""

    def __init__(
        self,
        name: str,
        recognizer: LicensePlateRecognizer,
        task_queue: "queue.Queue[OCRTask]",
        result_queue: "queue.Queue[OCRResult]",
        stop_event: threading.Event,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._recognizer = recognizer
        self._task_queue = task_queue
        self._result_queue = result_queue
        self._stop_event = stop_event

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._task_queue.get(timeout=CONFIG.OCR_QUEUE_TIMEOUT)
            except queue.Empty:
                continue
            if task is None:  # type: ignore[comparison-overlap]
                # Sentinel for shutdown
                break
            text, conf = self._recognise(task.crop_bgr)
            result = OCRResult(
                tracker_id=task.tracker_id,
                frame_index=task.frame_index,
                timestamp=task.timestamp,
                text=text,
                confidence=conf,
            )
            self._result_queue.put(result)

    def _recognise(self, crop_bgr: np.ndarray) -> Tuple[str, Optional[float]]:
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        
        # Try numpy array first (most common for fast-plate-ocr)
        try:
            payload = self._recognizer.run(crop_rgb)
            return parse_ocr_payload(payload)
        except Exception as exc:
            if CONFIG.VERBOSE:
                print(f"[debug] OCR with numpy array failed: {exc}", file=sys.stderr)
        
        # Try PIL Image
        try:
            image = Image.fromarray(crop_rgb)
            payload = self._recognizer.run(image)
            return parse_ocr_payload(payload)
        except Exception as exc:
            if CONFIG.VERBOSE:
                print(f"[debug] OCR with PIL Image failed: {exc}", file=sys.stderr)
        
        # Try specific method names
        for method_name in ("run_image", "__call__", "predict"):
            method = getattr(self._recognizer, method_name, None)
            if method is None:
                continue
            try:
                payload = method(crop_rgb)
                return parse_ocr_payload(payload)
            except Exception as exc:
                if CONFIG.VERBOSE:
                    print(f"[debug] OCR with {method_name} failed: {exc}", file=sys.stderr)
                continue
        
        print(f"[error] OCR worker: all methods failed. Available methods: {dir(self._recognizer)}", file=sys.stderr)
        return "", None


# --- Frame ingest ----------------------------------------------------------


class FrameGrabber(threading.Thread):
    """RTSP frame producer that keeps socket drained and sheds backlog."""

    def __init__(
        self,
        stream_url: str,
        frame_queue: "queue.Queue[FramePacket]",
        frame_stride: int,
        drop_oldest: bool,
        stop_event: threading.Event,
        use_gstreamer: bool = False,
        gstreamer_latency: int = 200,
        verbose: bool = False,
    ) -> None:
        super().__init__(name="frame-grabber", daemon=True)
        self._stream_url = stream_url
        self._queue = frame_queue
        self._stride = max(1, frame_stride)
        self._drop_oldest = drop_oldest
        self._stop_event = stop_event
        self._use_gstreamer = use_gstreamer
        self._gstreamer_latency = gstreamer_latency
        self._verbose = verbose
        self._capture: Optional[cv2.VideoCapture] = None
        self._start_monotonic = 0.0
        self.frame_index = 0
        self.dropped_frames = 0

    def run(self) -> None:
        self._start_monotonic = time.monotonic()
        self._capture = self._open_capture()
        if not self._capture or not self._capture.isOpened():
            print(f"[error] FrameGrabber could not open stream: {self._stream_url}", file=sys.stderr)
            self._stop_event.set()
            return
        while not self._stop_event.is_set():
            ok, frame = self._capture.read()
            if not ok or frame is None:
                print("[warn] FrameGrabber read failure, attempting to recover...", file=sys.stderr)
                time.sleep(0.1)
                continue
            self.frame_index += 1
            if self._stride > 1 and (self.frame_index % self._stride) != 0:
                continue
            timestamp = time.monotonic() - self._start_monotonic
            packet = FramePacket(frame_index=self.frame_index, timestamp=timestamp, image=frame)
            try:
                self._queue.put(packet, timeout=CONFIG.FRAME_QUEUE_TIMEOUT)
            except queue.Full:
                self.dropped_frames += 1
                if self._drop_oldest:
                    try:
                        _ = self._queue.get_nowait()
                    except queue.Empty:
                        continue
                    try:
                        self._queue.put(packet, timeout=CONFIG.FRAME_QUEUE_TIMEOUT)
                    except queue.Full:
                        self.dropped_frames += 1
                        continue
                else:
                    if self._verbose:
                        print(f"[drop] queue full, skipping frame {packet.frame_index}")
                    continue
        if self._capture is not None:
            self._capture.release()

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        has_gstreamer = opencv_supports_gstreamer()
        if self._use_gstreamer and has_gstreamer:
            pipeline = self._build_gstreamer_pipeline(self._stream_url, self._gstreamer_latency)
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap
            if self._verbose or CONFIG.VERBOSE:
                print("[warn] GStreamer pipeline failed to open, falling back to default backend.", file=sys.stderr)
            cap.release()
        elif self._use_gstreamer and not has_gstreamer:
            if self._verbose or CONFIG.VERBOSE:
                print("[warn] OpenCV built without GStreamer support; using default backend instead.", file=sys.stderr)
        cap = cv2.VideoCapture(self._stream_url)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _build_gstreamer_pipeline(url: str, latency_ms: int) -> str:
        return (
            f"rtspsrc location={url} latency={latency_ms} protocols=tcp ! "
            "rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! appsink drop=true sync=false"
        )


# --- CLI parsing -----------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Low-latency RTSP license plate capture",
        epilog="Edit the CONFIG block in the script to customize detection parameters."
    )
    parser.add_argument("--stream", type=str, required=True, help="RTSP stream URL")
    parser.add_argument("--debug", action="store_true", help="Debug logging (includes skipped detections)")
    return parser.parse_args()


# --- Device & recognizer helpers ------------------------------------------


def detect_device(requested_device: str = "auto") -> Tuple[str, List[str]]:
    if requested_device == "cpu":
        return "cpu", ["CPUExecutionProvider"]
    if TORCH_AVAILABLE:
        if requested_device == "cuda" or (requested_device == "auto" and torch.cuda.is_available()):
            return "cuda", ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        if requested_device == "mps" or (requested_device == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return "mps", ["CPUExecutionProvider"]
    return "cpu", ["CPUExecutionProvider"]


def ensure_weights_path(path: Path) -> Path:
    if path.exists():
        return path
    name = path.name
    if name.startswith("yolov11") and name.endswith("-license-plate.pt"):
        variant = name[len("yolov11"): len("yolov11") + 1]
        alt = Path("detector_weights") / f"license-plate-finetune-v1{variant}.pt"
        if alt.exists():
            return alt
    return path


# --- Detection pipeline ----------------------------------------------------


def process_frames(
    detector: YOLO,
    recognizer: LicensePlateRecognizer,
    frame_queue: "queue.Queue[FramePacket]",
    ocr_task_queue: "queue.Queue[OCRTask]",
    ocr_result_queue: "queue.Queue[OCRResult]",
    args: argparse.Namespace,
    stop_event: threading.Event,
) -> List[PlateRecord]:
    pending_tracks: Dict[int, PendingTrack] = {}
    committed_records: List[PlateRecord] = []
    rejection_stats = {
        "ocr_failed": 0,
        "ocr_confidence_low": 0,
        "invalid_format": 0,
        "duplicate": 0,
        "total_tracks": 0,
        "stale_tracks": 0,
    }
    crops_dir = CONFIG.OUTPUT_DIR / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Use configured min detection confidence for OCR
    min_detection_conf = CONFIG.MIN_DETECTION_CONF_FOR_OCR

    next_track_id = 1
    last_cleanup_frame = 0

    fps_report_interval = 10.0
    last_fps_report_time = time.monotonic()
    frames_since_report = 0
    last_report_frame_index = 0

    while not stop_event.is_set():
        try:
            packet = frame_queue.get(timeout=0.2)
        except queue.Empty:
            if stop_event.is_set():
                break
            # Still check OCR results while waiting
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            continue

        frame = packet.image
        frames_since_report += 1

        current_time = time.monotonic()
        if current_time - last_fps_report_time >= fps_report_interval:
            elapsed = current_time - last_fps_report_time
            frame_idx_delta = packet.frame_index - last_report_frame_index
            stream_fps = frame_idx_delta / elapsed if elapsed > 0 else 0.0
            processing_fps = frames_since_report / elapsed if elapsed > 0 else 0.0
            print(
                f"[fps] stream={stream_fps:.1f} processing={processing_fps:.1f} "
                f"queue={frame_queue.qsize()} plates={len(committed_records)}"
            )
            last_fps_report_time = current_time
            frames_since_report = 0
            last_report_frame_index = packet.frame_index
        results = detector.predict(source=frame, conf=CONFIG.DETECTION_CONFIDENCE, verbose=False)
        if not results:
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            continue

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.shape[0] == 0:
            _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
            continue

        xyxy = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist() if getattr(boxes, "conf", None) is not None else [0.0] * len(xyxy)
        
        if args.debug and len(xyxy) > 0:
            print(f"[detect] frame={packet.frame_index} detections={len(xyxy)} confidences={[f'{c:.3f}' for c in confs]}")

        for det_bbox, det_conf in zip(xyxy, confs):
            x1, y1, x2, y2 = det_bbox
            left = max(0, int(round(x1)))
            top = max(0, int(round(y1)))
            right = min(frame.shape[1], int(round(x2)))
            bottom = min(frame.shape[0], int(round(y2)))
            if left >= right or top >= bottom:
                continue
            cleaned_bbox = (left, top, right, bottom)
            area = bbox_area(cleaned_bbox)
            if area < CONFIG.MIN_PLATE_AREA or det_conf < min_detection_conf:
                if args.debug:
                    reason = "area" if area < CONFIG.MIN_PLATE_AREA else "confidence"
                    print(f"[skip] frame={packet.frame_index} reason={reason} conf={det_conf:.3f} bbox={cleaned_bbox}")
                continue

            best_track_id = None
            best_iou = 0.0
            for track_id, track in pending_tracks.items():
                if track.committed:
                    continue
                iou_val = compute_iou(cleaned_bbox, track.current_bbox)
                if iou_val > best_iou and iou_val >= CONFIG.IOU_THRESHOLD:
                    best_iou = iou_val
                    best_track_id = track_id

            if best_track_id is None:
                track_id = next_track_id
                next_track_id += 1
                rejection_stats["total_tracks"] += 1
                pending_tracks[track_id] = PendingTrack(
                    tracker_id=track_id,
                    first_seen_frame=packet.frame_index,
                    last_seen_frame=packet.frame_index,
                    last_seen_timestamp=packet.timestamp,
                    best_confidence=float(det_conf),
                    best_bbox=cleaned_bbox,
                    current_bbox=cleaned_bbox,
                    frames_seen=1,
                )
                track = pending_tracks[track_id]
            else:
                track = pending_tracks[best_track_id]
                track.last_seen_frame = packet.frame_index
                track.last_seen_timestamp = packet.timestamp
                track.current_bbox = cleaned_bbox
                track.frames_seen += 1
                if det_conf > track.best_confidence:
                    track.best_confidence = float(det_conf)
                    track.best_bbox = cleaned_bbox

            if track.committed:
                continue

            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            if track.best_crop is None or det_conf >= track.best_confidence:
                track.best_crop = crop

            if track.frames_seen < CONFIG.MIN_TRACK_FRAMES:
                continue

            if track.ocr_attempts >= CONFIG.MAX_OCR_ATTEMPTS or track.ocr_in_flight:
                continue

            if track.best_crop is not None:
                task = OCRTask(
                    tracker_id=track.tracker_id,
                    frame_index=packet.frame_index,
                    timestamp=packet.timestamp,
                    crop_bgr=track.best_crop.copy(),
                )
                try:
                    ocr_task_queue.put(task, timeout=CONFIG.OCR_QUEUE_TIMEOUT)
                    track.ocr_attempts += 1
                    track.ocr_in_flight = True
                except queue.Full:
                    if args.verbose:
                        print(f"[warn] OCR queue full, skipping OCR for track {track.tracker_id}")

        _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)

        if packet.frame_index - last_cleanup_frame >= CONFIG.MAX_TRACK_GAP:
            _cleanup_stale_tracks(pending_tracks, packet.frame_index, args, rejection_stats, committed_records, crops_dir)
            last_cleanup_frame = packet.frame_index

        if CONFIG.MAX_PLATES and len(committed_records) >= CONFIG.MAX_PLATES:
            print(f"[info] Reached plate limit ({CONFIG.MAX_PLATES}), stopping.")
            stop_event.set()
            break

    # Final drain before exiting
    _drain_ocr_results(pending_tracks, ocr_result_queue, args, rejection_stats, committed_records, crops_dir, stop_event)
    _cleanup_stale_tracks(pending_tracks, float("inf"), args, rejection_stats, committed_records, crops_dir)

    if CONFIG.VERBOSE or args.debug:
        print("Rejection stats:")
        for key, value in rejection_stats.items():
            print(f"  - {key}: {value}")

    return committed_records


def _drain_ocr_results(
    pending_tracks: Dict[int, PendingTrack],
    ocr_result_queue: "queue.Queue[OCRResult]",
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
    stop_event: threading.Event,
) -> None:
    while True:
        try:
            result = ocr_result_queue.get_nowait()
        except queue.Empty:
            return
        track = pending_tracks.get(result.tracker_id)
        if not track or track.committed:
            continue
        track.ocr_in_flight = False
        if result.text and len(result.text) >= CONFIG.MIN_OCR_CHARS:
            track.ocr_results.append((result.text, result.confidence))
            track.ocr_text, track.ocr_confidence = vote_best_ocr_result(track.ocr_results)
        if track.ocr_attempts < CONFIG.MAX_OCR_ATTEMPTS and (
            not track.ocr_text or len(track.ocr_text) < CONFIG.MIN_OCR_CHARS
        ):
            # Try again when detection loop decides
            continue
        _finalise_track(
            track,
            args,
            rejection_stats,
            committed_records,
            crops_dir,
            stop_event,
        )


def _finalise_track(
    track: PendingTrack,
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
    stop_event: threading.Event,
) -> None:
    if track.committed:
        return
    if not track.ocr_text or len(track.ocr_text) < CONFIG.MIN_OCR_CHARS:
        if track.ocr_attempts >= CONFIG.MAX_OCR_ATTEMPTS:
            rejection_stats["ocr_failed"] += 1
            if args.verbose or args.debug:
                texts = ", ".join(text for text, _ in track.ocr_results) or "<none>"
                print(
                    f"[reject] track={track.tracker_id:04d} reason='OCR failed' attempts={track.ocr_attempts} texts=[{texts}]"
                )
        return
    if track.ocr_confidence is not None and track.ocr_confidence < args.min_ocr_confidence:
        rejection_stats["ocr_confidence_low"] += 1
        if CONFIG.VERBOSE or args.debug:
            conf = track.ocr_confidence if track.ocr_confidence is not None else float("nan")
            print(
                f"[reject] track={track.tracker_id:04d} plate='{track.ocr_text}' reason='low OCR confidence' ocr_conf={conf:.3f}"
            )
        return
    if not CONFIG.SKIP_VALIDATION and not is_valid_swiss_plate(track.ocr_text, strict_canton=True):
        rejection_stats["invalid_format"] += 1
        if CONFIG.VERBOSE or args.debug:
            print(
                f"[reject] track={track.tracker_id:04d} plate='{track.ocr_text}' reason='format validation failed'"
            )
        return
    is_dup, delta = is_duplicate_text(track.ocr_text, committed_records, track.last_seen_timestamp, CONFIG.DUPLICATE_TIME_THRESHOLD)
    if is_dup:
        rejection_stats["duplicate"] += 1
        if CONFIG.VERBOSE or args.debug:
            delta_str = f"{delta:.1f}s" if delta is not None else "n/a"
            print(
                f"[reject] track={track.tracker_id:04d} plate='{track.ocr_text}' reason='duplicate' last_seen={delta_str}"
            )
        return
    if track.best_crop is None:
        return
    plate_id = f"track_{track.tracker_id:04d}"
    crop_path = crops_dir / f"{plate_id}_{track.ocr_text}.png"
    crop_rgb = cv2.cvtColor(track.best_crop, cv2.COLOR_BGR2RGB)
    Image.fromarray(crop_rgb).save(crop_path)
    record = PlateRecord(
        plate_id=plate_id,
        text=track.ocr_text,
        ocr_confidence=track.ocr_confidence,
        detection_confidence=track.best_confidence,
        frame_index=track.last_seen_frame,
        timestamp=track.last_seen_timestamp,
        crop_path=crop_path,
    )
    committed_records.append(record)
    track.committed = True
    
    # Always print detected plates (not duplicates)
    conf = track.ocr_confidence if track.ocr_confidence is not None else float("nan")
    print(
        f"✓ PLATE DETECTED: {track.ocr_text} | frame={track.last_seen_frame} | "
        f"det_conf={track.best_confidence:.3f} | ocr_conf={conf:.3f}"
    )
    
    if CONFIG.MAX_PLATES and len(committed_records) >= CONFIG.MAX_PLATES:
        stop_event.set()


def _cleanup_stale_tracks(
    pending_tracks: Dict[int, PendingTrack],
    current_frame: float,
    args: argparse.Namespace,
    rejection_stats: Dict[str, int],
    committed_records: List[PlateRecord],
    crops_dir: Path,
) -> None:
    stale_ids = [
        track_id
        for track_id, track in pending_tracks.items()
        if not track.committed and current_frame - track.last_seen_frame > CONFIG.MAX_TRACK_GAP
    ]
    for track_id in stale_ids:
        track = pending_tracks.pop(track_id)
        rejection_stats["stale_tracks"] += 1
        _finalise_track(track, args, rejection_stats, committed_records, crops_dir, threading.Event())


# --- Output helpers --------------------------------------------------------


def write_summary(records: List[PlateRecord], output_dir: Path) -> None:
    summary = [
        {
            "plate_id": record.plate_id,
            "text": record.text,
            "ocr_confidence": record.ocr_confidence,
            "detection_confidence": record.detection_confidence,
            "frame_index": record.frame_index,
            "timestamp": record.timestamp,
            "crop_path": str(record.crop_path.relative_to(output_dir)),
        }
        for record in records
    ]
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))


# --- Main ------------------------------------------------------------------


def main() -> int:
    args = parse_args()

    if not args.stream.strip():
        print("[error] Missing RTSP stream URL", file=sys.stderr)
        return 1

    weights_path = ensure_weights_path(CONFIG.DETECTOR_WEIGHTS)
    if not weights_path.exists():
        print(f"[error] Detector weights not found: {weights_path}", file=sys.stderr)
        return 1

    output_dir = CONFIG.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    yolo_device, ocr_providers = detect_device(CONFIG.DEVICE)
    
    print("Configuration:")
    print(f"  - Stream URL: {args.stream}")
    print(f"  - Weights: {weights_path}")
    print(f"  - Device: YOLO={yolo_device}")
    print(f"  - Detection confidence: {CONFIG.DETECTION_CONFIDENCE}")
    print(f"  - Min detection conf for OCR: {CONFIG.MIN_DETECTION_CONF_FOR_OCR}")
    print(f"  - Frame stride: {CONFIG.FRAME_STRIDE}")
    print(f"  - Frame queue size: {CONFIG.FRAME_QUEUE_SIZE}")
    print(f"  - OCR min confidence: {CONFIG.MIN_OCR_CONFIDENCE}")
    print(f"  - Min track frames: {CONFIG.MIN_TRACK_FRAMES}")
    print(f"  - Max plates: {CONFIG.MAX_PLATES if CONFIG.MAX_PLATES else 'unlimited'}")
    print(f"  - Drop oldest frame: {'yes' if CONFIG.DROP_OLDEST_FRAME else 'no'}")
    print(f"  - GStreamer: {'yes' if CONFIG.USE_GSTREAMER else 'no'}")
    print(f"  - Debug: {'yes' if args.debug else 'no'}")
    print(f"  - OCR workers: {CONFIG.OCR_WORKERS}")
    print(f"  - OCR task queue size: {CONFIG.OCR_TASK_QUEUE_SIZE}")

    detector = YOLO(weights_path.as_posix())
    detector.to(yolo_device)

    if TORCH_AVAILABLE and yolo_device == "cuda":
        print(f"  ✓ CUDA GPU: {torch.cuda.get_device_name(0)}")
    elif TORCH_AVAILABLE and yolo_device == "mps":
        print("  ✓ Apple MPS detected")
    else:
        print("  ℹ Using CPU for YOLO")

    # Initialize OCR recognizer with configured providers
    if CONFIG.OCR_PROVIDERS:
        provider_args = CONFIG.OCR_PROVIDERS
    else:
        provider_args = ocr_providers
    
    try:
        recognizer = LicensePlateRecognizer(model_name=CONFIG.OCR_MODEL, providers=provider_args)
    except TypeError:
        try:
            recognizer = LicensePlateRecognizer(model_name=CONFIG.OCR_MODEL, execution_providers=provider_args)
        except (TypeError, AttributeError):
            recognizer = LicensePlateRecognizer(CONFIG.OCR_MODEL)
    
    print("  ℹ OCR providers:", getattr(recognizer, "providers", "default"))

    frame_queue: "queue.Queue[FramePacket]" = queue.Queue(maxsize=max(1, CONFIG.FRAME_QUEUE_SIZE))
    ocr_task_queue: "queue.Queue[OCRTask]" = queue.Queue(maxsize=max(1, CONFIG.OCR_TASK_QUEUE_SIZE))
    ocr_result_queue: "queue.Queue[OCRResult]" = queue.Queue()

    stop_event = threading.Event()

    def _handle_sigint(signum, frame):
        print("\n[info] Interrupt received, shutting down...")
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sigint)

    grabber = FrameGrabber(
        stream_url=args.stream,
        frame_queue=frame_queue,
        frame_stride=CONFIG.FRAME_STRIDE,
        drop_oldest=CONFIG.DROP_OLDEST_FRAME,
        stop_event=stop_event,
        use_gstreamer=CONFIG.USE_GSTREAMER,
        gstreamer_latency=CONFIG.GSTREAMER_LATENCY,
        verbose=args.debug,
    )
    grabber.start()

    ocr_workers: List[OcrWorker] = []
    for worker_idx in range(CONFIG.OCR_WORKERS):
        worker = OcrWorker(
            name=f"ocr-worker-{worker_idx+1}",
            recognizer=recognizer,
            task_queue=ocr_task_queue,
            result_queue=ocr_result_queue,
            stop_event=stop_event,
        )
        worker.start()
        ocr_workers.append(worker)

    try:
        records = process_frames(
            detector=detector,
            recognizer=recognizer,
            frame_queue=frame_queue,
            ocr_task_queue=ocr_task_queue,
            ocr_result_queue=ocr_result_queue,
            args=args,
            stop_event=stop_event,
        )
    finally:
        stop_event.set()
        # Send one sentinel per worker to stop them cleanly
        for _ in ocr_workers:
            try:
                ocr_task_queue.put_nowait(None)  # Sentinel for OCR worker
            except queue.Full:
                break
        grabber.join(timeout=2.0)
        for worker in ocr_workers:
            worker.join(timeout=2.0)

    write_summary(records, output_dir)
    
    # Always show summary
    print("\n" + "="*70)
    print(f"SESSION COMPLETE: Captured {len(records)} unique plate(s)")
    print("="*70)
    if records:
        print("\nDetected plates:")
        for i, record in enumerate(records, 1):
            conf = record.ocr_confidence if record.ocr_confidence is not None else float("nan")
            print(f"  {i}. {record.text} (frame {record.frame_index}, ocr_conf={conf:.3f})")
    print(f"\nSummary saved to: {output_dir / 'summary.json'}")
    if grabber.dropped_frames:
        print(f"Frames dropped: {grabber.dropped_frames}")
    print("="*70 + "\n")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
