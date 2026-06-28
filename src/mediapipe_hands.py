import os
from pathlib import Path

import cv2
import numpy as np

from src.model_paths import DEFAULT_HAND_LANDMARKER_MODEL, PROJECT_ROOT


CACHE_DIR = PROJECT_ROOT / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

import mediapipe as mp  # noqa: E402


RUNNING_MODE_IMAGE = "image"
RUNNING_MODE_VIDEO = "video"

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def landmark_list(hand_landmarks):
    return hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks


def bgr_to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


class LegacyHandsDetector:
    def __init__(
        self,
        running_mode,
        num_hands,
        min_detection_confidence,
        min_tracking_confidence,
    ):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=running_mode == RUNNING_MODE_IMAGE,
            max_num_hands=num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect_image(self, image_bgr):
        results = self._hands.process(bgr_to_rgb(image_bgr))
        return results.multi_hand_landmarks or []

    def detect_video(self, image_bgr, timestamp_ms):
        return self.detect_image(image_bgr)

    def close(self):
        self._hands.close()


class TasksHandsDetector:
    def __init__(
        self,
        model_path,
        running_mode,
        num_hands,
        min_detection_confidence,
        min_presence_confidence,
        min_tracking_confidence,
    ):
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                "Modelo do MediaPipe Hands nao encontrado: "
                f"{model_path}\n"
                "Baixe com: python baixar_modelo_mediapipe.py"
            )

        task_running_mode = (
            vision.RunningMode.IMAGE
            if running_mode == RUNNING_MODE_IMAGE
            else vision.RunningMode.VIDEO
        )
        base_options = python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=task_running_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def _to_mp_image(self, image_bgr):
        image_rgb = np.ascontiguousarray(bgr_to_rgb(image_bgr))
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    def detect_image(self, image_bgr):
        result = self._detector.detect(self._to_mp_image(image_bgr))
        return result.hand_landmarks or []

    def detect_video(self, image_bgr, timestamp_ms):
        result = self._detector.detect_for_video(self._to_mp_image(image_bgr), timestamp_ms)
        return result.hand_landmarks or []

    def close(self):
        self._detector.close()


def create_hand_landmarker(
    model_path=DEFAULT_HAND_LANDMARKER_MODEL,
    running_mode=RUNNING_MODE_IMAGE,
    num_hands=1,
    min_detection_confidence=0.5,
    min_presence_confidence=0.5,
    min_tracking_confidence=0.5,
):
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        return LegacyHandsDetector(
            running_mode=running_mode,
            num_hands=num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    return TasksHandsDetector(
        model_path=model_path,
        running_mode=running_mode,
        num_hands=num_hands,
        min_detection_confidence=min_detection_confidence,
        min_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def detect_image(detector, image_bgr):
    return detector.detect_image(image_bgr)


def detect_video(detector, image_bgr, timestamp_ms):
    return detector.detect_video(image_bgr, timestamp_ms)


def draw_hand_landmarks(frame, hand_landmarks):
    height, width = frame.shape[:2]
    landmarks = landmark_list(hand_landmarks)

    for start, end in HAND_CONNECTIONS:
        start_point = landmarks[start]
        end_point = landmarks[end]
        x1, y1 = int(start_point.x * width), int(start_point.y * height)
        x2, y2 = int(end_point.x * width), int(end_point.y * height)
        cv2.line(frame, (x1, y1), (x2, y2), (80, 220, 120), 2)

    for landmark in landmarks:
        x, y = int(landmark.x * width), int(landmark.y * height)
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 5, (30, 120, 255), 1)
