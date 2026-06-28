from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FEATURE_SIZE = 21 * 3


def iter_image_files(folder):
    folder = Path(folder)
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def normalize_landmarks(hand_landmarks):
    landmarks = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
    coords = np.array(
        [[landmark.x, landmark.y, landmark.z] for landmark in landmarks],
        dtype=np.float32,
    )

    coords -= coords[0]
    scale = np.max(np.linalg.norm(coords[:, :2], axis=1))
    if scale < 1e-6:
        scale = 1.0

    coords /= scale
    return coords.reshape(-1).astype(np.float32)


def extract_features_from_bgr(image_bgr, hands):
    from src.mediapipe_hands import detect_image

    hand_landmarks_list = detect_image(hands, image_bgr)
    if not hand_landmarks_list:
        return None, None

    hand_landmarks = hand_landmarks_list[0]
    return normalize_landmarks(hand_landmarks), hand_landmarks


def load_image_bgr(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Nao foi possivel ler a imagem: {path}")
    return image
