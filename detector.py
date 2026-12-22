"""Phone detection (YOLOv8n) + hand-proximity interaction tracking (MediaPipe)."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
YOLO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
HAND_TASK_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# COCO class ID for "cell phone"
CELL_PHONE_CLASS_ID = 67

HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class PhoneBox:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass
class DetectionResult:
    annotated_frame: np.ndarray
    phone_visible: bool = False
    hand_near_phone: bool = False
    probable_usage: bool = False
    alert_ready: bool = False
    usage_duration_sec: float = 0.0
    consecutive_frames: int = 0
    best_confidence: float = 0.0
    status: str = "focused"  # focused | phone_visible | probable_usage | distracted
    hand_backend: str = "none"
    phones: list[PhoneBox] = field(default_factory=list)


def _download_hand_task_model(dest: Path = HAND_TASK_PATH) -> bool:
    """Best-effort download of MediaPipe HandLandmarker task model."""
    if dest.exists():
        return True
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HAND_TASK_URL, str(dest))
        return dest.exists()
    except Exception:
        return False


def _point_near_box(
    px: int, py: int, box: PhoneBox, margin_ratio: float = 0.25
) -> bool:
    """Return True if point (px, py) lies inside the phone box expanded by margin."""
    w = max(1, box.x2 - box.x1)
    h = max(1, box.y2 - box.y1)
    pad_x = int(w * margin_ratio) + 18
    pad_y = int(h * margin_ratio) + 18
    return (
        (box.x1 - pad_x) <= px <= (box.x2 + pad_x)
        and (box.y1 - pad_y) <= py <= (box.y2 + pad_y)
    )


class DoomscrollDetector:
    """Detects probable mobile phone usage by combining YOLO + MediaPipe hands."""

    def __init__(
        self,
        phone_conf: float = 0.30,
        min_consecutive_frames: int = 4,
        usage_time_threshold_sec: float = 1.5,
        grace_gap_sec: float = 0.7,
        proximity_margin: float = 0.25,
        detect_every_n: int = 2,
    ) -> None:
        self.phone_conf = float(phone_conf)
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.usage_time_threshold_sec = max(0.3, float(usage_time_threshold_sec))
        self.grace_gap_sec = max(0.1, float(grace_gap_sec))
        self.proximity_margin = max(0.0, float(proximity_margin))
        self.detect_every_n = max(1, int(detect_every_n))

        self._frame_count = 0
        self._last_phones: list[PhoneBox] = []
        self._last_hands_px: list[list[tuple[int, int]]] = []

        # Tracking state for distinguishing idle phone vs probable usage
        self._consecutive_usage_frames = 0
        self._usage_start_time: float | None = None
        self._last_usage_seen_time: float = 0.0

        self._yolo = self._load_yolo()
        self._hand_backend, self._hand_detector = self._load_hand_tracker()

    def _load_yolo(self) -> Any:
        from ultralytics import YOLO

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        return YOLO(str(YOLO_MODEL_PATH))

    def _load_hand_tracker(self) -> tuple[str, Any]:
        """Support both legacy mp.solutions.hands and modern mp.tasks HandLandmarker."""
        try:
            import mediapipe as mp
        except Exception:
            return "none", None

        # 1) Legacy API (MediaPipe <= 0.10.x)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                return "mediapipe_solutions", hands
            except Exception:
                pass

        # 2) Modern Tasks API (MediaPipe 0.10.14+ / 1.x)
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            if _download_hand_task_model(HAND_TASK_PATH):
                base_opts = mp_python.BaseOptions(
                    model_asset_path=str(HAND_TASK_PATH)
                )
                opts = mp_vision.HandLandmarkerOptions(
                    base_options=base_opts,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                landmarker = mp_vision.HandLandmarker.create_from_options(opts)
                return "mediapipe_tasks", landmarker
        except Exception:
            pass

        return "none", None

    @property
    def hand_backend(self) -> str:
        return self._hand_backend

    def update_settings(
        self,
        phone_conf: float | None = None,
        min_consecutive_frames: int | None = None,
        usage_time_threshold_sec: float | None = None,
        proximity_margin: float | None = None,
    ) -> None:
        if phone_conf is not None:
            self.phone_conf = float(phone_conf)
        if min_consecutive_frames is not None:
            self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        if usage_time_threshold_sec is not None:
            self.usage_time_threshold_sec = max(0.3, float(usage_time_threshold_sec))
        if proximity_margin is not None:
            self.proximity_margin = max(0.0, float(proximity_margin))

    def reset_tracking(self) -> None:
        self._consecutive_usage_frames = 0
        self._usage_start_time = None
        self._last_usage_seen_time = 0.0

    def _detect_phones(self, frame: np.ndarray) -> list[PhoneBox]:
        phones: list[PhoneBox] = []
        results = self._yolo.predict(
            source=frame,
            classes=[CELL_PHONE_CLASS_ID],
            conf=self.phone_conf,
            imgsz=640,
            verbose=False,
        )
        if not results:
            return phones
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return phones

        h, w = frame.shape[:2]
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            x1 = max(0, min(w - 1, int(xyxy[0])))
            y1 = max(0, min(h - 1, int(xyxy[1])))
            x2 = max(0, min(w - 1, int(xyxy[2])))
            y2 = max(0, min(h - 1, int(xyxy[3])))
            phones.append(PhoneBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf))
        return phones

    def _detect_hands(self, frame_rgb: np.ndarray) -> list[list[tuple[int, int]]]:
        if self._hand_detector is None:
            return []
        h, w = frame_rgb.shape[:2]
        hands_px: list[list[tuple[int, int]]] = []

        if self._hand_backend == "mediapipe_solutions":
            res = self._hand_detector.process(frame_rgb)
            if res.multi_hand_landmarks:
                for hand_lm in res.multi_hand_landmarks:
                    pts = [
                        (int(lm.x * w), int(lm.y * h)) for lm in hand_lm.landmark
                    ]
                    hands_px.append(pts)
        elif self._hand_backend == "mediapipe_tasks":
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            res = self._hand_detector.detect(mp_image)
            if res.hand_landmarks:
                for hand_lm in res.hand_landmarks:
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lm]
                    hands_px.append(pts)
        return hands_px

    def _check_hand_phone_proximity(
        self,
        phones: list[PhoneBox],
        hands_px: list[list[tuple[int, int]]],
    ) -> bool:
        if not phones:
            return False

        # If hand tracker is unavailable, treat only large/close phones as probable
        # usage so a tiny phone resting far on the desk doesn't spam false alerts.
        if self._hand_backend == "none":
            return any((p.x2 - p.x1) * (p.y2 - p.y1) >= 4500 for p in phones)

        if not hands_px:
            return False

        for phone in phones:
            for hand_pts in hands_px:
                # Key landmarks: wrist, thumb/index/middle/ring/pinky tips & MCPs
                for px, py in hand_pts:
                    if _point_near_box(px, py, phone, self.proximity_margin):
                        return True
        return False

    def _draw_overlays(
        self,
        frame: np.ndarray,
        phones: list[PhoneBox],
        hands_px: list[list[tuple[int, int]]],
        status: str,
        usage_duration: float,
    ) -> np.ndarray:
        out = frame.copy()

        # Draw subtle hand skeletons
        for pts in hands_px:
            for a, b in HAND_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(out, pts[a], pts[b], (180, 140, 255), 1, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(out, (px, py), 2, (230, 210, 255), -1, cv2.LINE_AA)

        # Draw phone bounding boxes color-coded by status
        if status == "distracted":
            color = (70, 70, 255)   # red (BGR)
        elif status == "probable_usage":
            color = (0, 165, 255)   # orange
        elif status == "phone_visible":
            color = (0, 220, 255)   # amber/yellow
        else:
            color = (120, 230, 120) # green

        for p in phones:
            cv2.rectangle(out, (p.x1, p.y1), (p.x2, p.y2), color, 2)
            if status == "phone_visible":
                label = f"Phone visible ({p.confidence:.0%})"
            elif status in ("probable_usage", "distracted"):
                label = f"Using phone {usage_duration:.1f}s/{self.usage_time_threshold_sec:.1f}s"
            else:
                label = f"Phone {p.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th + 8, p.y1 - 8)
            cv2.rectangle(out, (p.x1, ly - th - 6), (p.x1 + tw + 8, ly + 4), color, -1)
            cv2.putText(
                out,
                label,
                (p.x1 + 4, ly - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 20),
                2,
                cv2.LINE_AA,
            )

        # Compact status pill at top-left
        pill_text = {
            "focused": "FOCUSED",
            "phone_visible": "PHONE VISIBLE (IDLE)",
            "probable_usage": f"HOLDING PHONE ({usage_duration:.1f}s)",
            "distracted": "DOOMSCROLL DETECTED!",
        }.get(status, "MONITORING")
        (tw, th), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (12, 12), (28 + tw, 28 + th), (18, 22, 32), -1)
        cv2.rectangle(out, (12, 12), (28 + tw, 28 + th), color, 2)
        cv2.putText(
            out,
            pill_text,
            (20, 20 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        # Progress bar while building up to usage_time_threshold_sec
        if status == "probable_usage":
            progress = min(1.0, usage_duration / self.usage_time_threshold_sec)
            bar_w = max(160, tw + 16)
            bx, by, bh = 12, 36 + th, 8
            cv2.rectangle(out, (bx, by), (bx + bar_w, by + bh), (40, 45, 60), -1)
            cv2.rectangle(
                out, (bx, by), (bx + int(bar_w * progress), by + bh), color, -1
            )

        return out

    def process_frame(
        self, frame_bgr: np.ndarray, now: float | None = None
    ) -> DetectionResult:
        """Analyze one BGR webcam frame and update consecutive-frame usage state."""
        now = time.monotonic() if now is None else now
        self._frame_count += 1

        # Throttle heavy inference for smooth CPU playback
        ran_inference = (self._frame_count % self.detect_every_n == 1) or (
            self.detect_every_n == 1
        )
        if ran_inference:
            self._last_phones = self._detect_phones(frame_bgr)
            if self._last_phones and self._hand_detector is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                self._last_hands_px = self._detect_hands(frame_rgb)
            else:
                self._last_hands_px = []

        phones = self._last_phones
        hands_px = self._last_hands_px
        phone_visible = len(phones) > 0
        best_conf = max((p.confidence for p in phones), default=0.0)
        hand_near = self._check_hand_phone_proximity(phones, hands_px)

        if ran_inference:
            if hand_near:
                self._consecutive_usage_frames += 1
                if self._usage_start_time is None:
                    self._usage_start_time = now
                self._last_usage_seen_time = now
            elif (
                self._usage_start_time is not None
                and (now - self._last_usage_seen_time) > self.grace_gap_sec
            ):
                self.reset_tracking()

        usage_duration = (
            max(0.0, now - self._usage_start_time)
            if self._usage_start_time is not None
            else 0.0
        )
        frames_met = self._consecutive_usage_frames >= self.min_consecutive_frames
        time_met = usage_duration >= self.usage_time_threshold_sec
        alert_ready = bool(frames_met and time_met)

        if alert_ready:
            status = "distracted"
        elif hand_near or (self._usage_start_time is not None):
            status = "probable_usage"
        elif phone_visible:
            status = "phone_visible"
        else:
            status = "focused"

        annotated = self._draw_overlays(
            frame_bgr, phones, hands_px, status, usage_duration
        )
        return DetectionResult(
            annotated_frame=annotated,
            phone_visible=phone_visible,
            hand_near_phone=hand_near,
            probable_usage=status in ("probable_usage", "distracted"),
            alert_ready=alert_ready,
            usage_duration_sec=usage_duration,
            consecutive_frames=self._consecutive_usage_frames,
            best_confidence=best_conf,
            status=status,
            hand_backend=self._hand_backend,
            phones=phones,
        )

    def close(self) -> None:
        if self._hand_detector is not None:
            try:
                self._hand_detector.close()
            except Exception:
                pass
            self._hand_detector = None
