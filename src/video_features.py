import json
import random
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from src.hand_features import FEATURE_SIZE


VIDEO_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm"}
DEFAULT_SEQUENCE_LENGTH = 30
MAX_DYNAMIC_HANDS = 2
DYNAMIC_FRAME_SIZE = FEATURE_SIZE * MAX_DYNAMIC_HANDS + MAX_DYNAMIC_HANDS

KNOWN_GESTURE_LABELS = {
    "oi": "Oi",
    "tudo bem": "Tudo bem",
    "meu nome e": "Meu nome \u00e9",
}


def dynamic_feature_size(sequence_length=DEFAULT_SEQUENCE_LENGTH):
    return sequence_length * DYNAMIC_FRAME_SIZE * 2


def clean_label(value):
    value = Path(value).stem if Path(value).suffix else str(value)
    value = value.replace("_", " ").replace("-", " ")
    value = re.sub(r"\s+", " ", value).strip().lower()
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return KNOWN_GESTURE_LABELS.get(ascii_value, value.title())


def slugify_label(label):
    ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    ascii_label = ascii_label.lower()
    ascii_label = re.sub(r"[^a-z0-9]+", "_", ascii_label).strip("_")
    return ascii_label or "gesto"


def iter_video_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            yield path


def label_from_video_path(path, manifest_labels=None):
    path = Path(path)
    resolved = str(path)
    if manifest_labels and resolved in manifest_labels:
        return manifest_labels[resolved]

    if path.parent.name not in {"mov", "archive", "."}:
        return clean_label(path.parent.name)
    return clean_label(path.stem)


def load_augmentation_manifest(aug_dir):
    manifest_path = Path(aug_dir) / "manifest.json"
    if not manifest_path.is_file():
        return {}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = {}
    for item in manifest.get("videos", []):
        video_path = item.get("path")
        label = item.get("label")
        if video_path and label:
            labels[str(Path(video_path))] = label
    return labels


def read_video_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Nao foi possivel abrir o video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)

    capture.release()
    if not frames:
        raise ValueError(f"Video sem frames uteis: {video_path}")
    return frames, fps


def random_augmentation_params(rng):
    blur_kernel = rng.choice([0, 0, 0, 3])
    return {
        "angle": rng.uniform(-8.0, 8.0),
        "scale": rng.uniform(0.92, 1.08),
        "translate_x": rng.uniform(-0.045, 0.045),
        "translate_y": rng.uniform(-0.045, 0.045),
        "contrast": rng.uniform(0.78, 1.22),
        "brightness": rng.uniform(-32.0, 32.0),
        "gamma": rng.uniform(0.82, 1.18),
        "noise": rng.uniform(0.0, 6.0),
        "blur_kernel": blur_kernel,
        "trim_start": rng.randint(0, 3),
        "trim_end": rng.randint(0, 3),
        "speed": rng.uniform(0.88, 1.14),
    }


def transform_frame(frame, params, rng):
    height, width = frame.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, params["angle"], params["scale"])
    matrix[0, 2] += params["translate_x"] * width
    matrix[1, 2] += params["translate_y"] * height

    transformed = cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    transformed = cv2.convertScaleAbs(
        transformed,
        alpha=params["contrast"],
        beta=params["brightness"],
    )

    gamma = max(0.1, params["gamma"])
    lut = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    transformed = cv2.LUT(transformed, lut)

    if params["noise"] > 0:
        noise = rng.normal(0, params["noise"], transformed.shape).astype(np.float32)
        transformed = np.clip(transformed.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if params["blur_kernel"]:
        transformed = cv2.GaussianBlur(transformed, (params["blur_kernel"], params["blur_kernel"]), 0)

    return transformed


def resample_frames(frames, target_count):
    if len(frames) == target_count:
        return frames

    indexes = np.linspace(0, len(frames) - 1, target_count)
    return [frames[int(round(index))] for index in indexes]


def augment_video_frames(frames, params, seed):
    rng = np.random.default_rng(seed)
    start = min(params["trim_start"], max(0, len(frames) - 2))
    end_trim = min(params["trim_end"], max(0, len(frames) - start - 2))
    working = frames[start : len(frames) - end_trim if end_trim else len(frames)]

    target_count = max(12, int(round(len(working) / params["speed"])))
    working = resample_frames(working, target_count)
    return [transform_frame(frame, params, rng) for frame in working]


def write_video(video_path, frames, fps):
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise ValueError(f"Nao foi possivel criar o video: {video_path}")

    for frame in frames:
        writer.write(frame)
    writer.release()


def _landmark_points(hand_landmarks):
    return hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks


def dynamic_frame_features(hand_landmarks_list):
    hands = list(hand_landmarks_list or [])
    hands = sorted(hands, key=lambda hand: _landmark_points(hand)[0].x)
    hands = hands[:MAX_DYNAMIC_HANDS]

    frame = np.zeros((MAX_DYNAMIC_HANDS, 21, 3), dtype=np.float32)
    presence = np.zeros((MAX_DYNAMIC_HANDS,), dtype=np.float32)
    all_xy = []

    for index, hand in enumerate(hands):
        points = _landmark_points(hand)
        coords = np.array([[point.x, point.y, point.z] for point in points], dtype=np.float32)
        frame[index] = coords
        presence[index] = 1.0
        all_xy.append(coords[:, :2])

    if all_xy:
        xy = np.vstack(all_xy)
        center = np.mean(xy, axis=0)
        scale = np.max(np.linalg.norm(xy - center, axis=1))
        if scale < 1e-6:
            scale = 1.0

        for index in range(MAX_DYNAMIC_HANDS):
            if presence[index]:
                frame[index, :, 0] = (frame[index, :, 0] - center[0]) / scale
                frame[index, :, 1] = (frame[index, :, 1] - center[1]) / scale
                frame[index, :, 2] = frame[index, :, 2] / scale

    return np.concatenate([frame.reshape(-1), presence]).astype(np.float32)


def resample_sequence(sequence, target_length):
    sequence = np.asarray(sequence, dtype=np.float32)
    if len(sequence) == target_length:
        return sequence

    if len(sequence) == 1:
        return np.repeat(sequence, target_length, axis=0)

    source_x = np.linspace(0.0, 1.0, len(sequence))
    target_x = np.linspace(0.0, 1.0, target_length)
    resampled = np.empty((target_length, sequence.shape[1]), dtype=np.float32)

    for feature_index in range(sequence.shape[1]):
        resampled[:, feature_index] = np.interp(target_x, source_x, sequence[:, feature_index])

    return resampled


def sequence_feature_from_frames(frame_features, sequence_length=DEFAULT_SEQUENCE_LENGTH):
    sequence = resample_sequence(frame_features, sequence_length)
    deltas = np.vstack([np.zeros((1, sequence.shape[1]), dtype=np.float32), np.diff(sequence, axis=0)])
    return np.concatenate([sequence, deltas], axis=1).reshape(-1).astype(np.float32)


def presence_ratio_from_frames(frame_features):
    sequence = np.asarray(frame_features, dtype=np.float32)
    if len(sequence) == 0:
        return 0.0
    presence = sequence[:, -MAX_DYNAMIC_HANDS:].sum(axis=1) > 0
    return float(np.mean(presence))


def motion_score_from_frames(frame_features):
    sequence = np.asarray(frame_features, dtype=np.float32)
    if len(sequence) < 2:
        return 0.0

    coords = sequence[:, : FEATURE_SIZE * MAX_DYNAMIC_HANDS]
    presence = sequence[:, -MAX_DYNAMIC_HANDS:].sum(axis=1) > 0
    valid_pairs = presence[1:] & presence[:-1]
    if not np.any(valid_pairs):
        return 0.0

    diffs = np.abs(np.diff(coords, axis=0))[valid_pairs]
    return float(np.mean(diffs))
