import argparse
import json
import time
import unicodedata
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from src.hand_features import FEATURE_SIZE, normalize_landmarks
from src.mediapipe_hands import (
    DEFAULT_HAND_LANDMARKER_MODEL,
    RUNNING_MODE_VIDEO,
    create_hand_landmarker,
    detect_video,
    draw_hand_landmarks,
)
from src.video_features import (
    DEFAULT_SEQUENCE_LENGTH,
    dynamic_feature_size,
    dynamic_frame_features,
    motion_score_from_frames,
    presence_ratio_from_frames,
    sequence_feature_from_frames,
)


DEFAULT_MODEL_PATH = Path("modelo/libras_knn.xml")
DEFAULT_LABELS_PATH = Path("modelo/labels.json")
DEFAULT_MOV_MODEL_PATH = Path("modelo/libras_movimentos_knn.xml")
DEFAULT_MOV_LABELS_PATH = Path("modelo/movimentos_labels.json")


def cv_text(value):
    return unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tradutor de Libras em tempo real para sinais estaticos do alfabeto."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, type=Path)
    parser.add_argument("--mov-model", default=DEFAULT_MOV_MODEL_PATH, type=Path)
    parser.add_argument("--mov-labels", default=DEFAULT_MOV_LABELS_PATH, type=Path)
    parser.add_argument("--hand-model", default=DEFAULT_HAND_LANDMARKER_MODEL, type=Path)
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--cooldown", default=2.0, type=float)
    parser.add_argument("--k", default=None, type=int)
    parser.add_argument("--desativar-movimentos", action="store_true")
    parser.add_argument("--dynamic-threshold", default=0.75, type=float)
    parser.add_argument("--movement-threshold", default=None, type=float)
    parser.add_argument("--min-dynamic-presence", default=0.45, type=float)
    parser.add_argument("--min-detection-confidence", default=0.7, type=float)
    parser.add_argument("--min-tracking-confidence", default=0.7, type=float)
    return parser.parse_args()


def load_labels(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo de labels nao encontrado: {path}. Rode treinar_modelo.py primeiro."
        )

    metadata = json.loads(path.read_text(encoding="utf-8"))
    labels = metadata.get("labels", [])
    if not labels:
        raise ValueError(f"Arquivo de labels invalido: {path}")

    if metadata.get("feature_size") != FEATURE_SIZE:
        raise ValueError("O tamanho dos landmarks do modelo nao bate com o codigo atual.")

    return metadata, labels


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo nao encontrado: {path}. Rode treinar_modelo.py primeiro."
        )

    model = cv2.ml.KNearest_load(str(path))
    if model.empty():
        raise ValueError(f"Nao foi possivel carregar o modelo: {path}")
    return model


def load_dynamic_resources(args):
    if args.desativar_movimentos:
        return None, None, None

    if not args.mov_model.is_file() or not args.mov_labels.is_file():
        return None, None, None

    metadata = json.loads(args.mov_labels.read_text(encoding="utf-8"))
    labels = metadata.get("labels", [])
    sequence_length = int(metadata.get("sequence_length", DEFAULT_SEQUENCE_LENGTH))
    expected_size = dynamic_feature_size(sequence_length)

    if metadata.get("feature_size") != expected_size:
        raise ValueError("O tamanho das features do modelo de movimentos nao bate com o codigo atual.")

    model = load_model(args.mov_model)
    return model, metadata, labels


def predict_letter(model, labels, features, k):
    sample = np.array(features, dtype=np.float32).reshape(1, -1)
    _, results, neighbors, _ = model.findNearest(sample, k)

    predicted_id = int(results[0][0])
    letter = labels[predicted_id] if 0 <= predicted_id < len(labels) else "?"

    neighbor_ids = [int(value) for value in neighbors.reshape(-1)]
    votes = neighbor_ids.count(predicted_id)
    confidence = votes / max(1, len(neighbor_ids))

    return letter, confidence


def predict_gesture(model, labels, features, k):
    sample = np.array(features, dtype=np.float32).reshape(1, -1)
    _, results, neighbors, _ = model.findNearest(sample, k)

    predicted_id = int(results[0][0])
    gesture = labels[predicted_id] if 0 <= predicted_id < len(labels) else ""

    neighbor_ids = [int(value) for value in neighbors.reshape(-1)]
    votes = neighbor_ids.count(predicted_id)
    confidence = votes / max(1, len(neighbor_ids))

    return gesture, confidence


def draw_panel(frame, top=True, height=92):
    overlay = frame.copy()
    h, w = frame.shape[:2]
    y1 = 0 if top else h - height
    y2 = height if top else h
    cv2.rectangle(overlay, (0, y1), (w, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)


def wrap_by_pixels(text, max_width, font, scale, thickness):
    if not text:
        return [""]

    lines = []
    current = ""
    for char in text:
        test = current + char
        width = cv2.getTextSize(test, font, scale, thickness)[0][0]
        if current and width > max_width:
            lines.append(current)
            current = char
        else:
            current = test

    if current:
        lines.append(current)

    return lines


def draw_history(frame, text):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.82
    thickness = 2
    margin = 24
    line_height = 34
    max_width = w - 2 * margin
    lines = wrap_by_pixels(text, max_width, font, scale, thickness)[-3:]
    panel_height = max(92, 28 + line_height * len(lines))

    draw_panel(frame, top=False, height=panel_height)
    cv2.putText(frame, "Frase:", (margin, h - panel_height + 30), font, 0.72, (180, 220, 255), 2)

    start_y = h - panel_height + 66
    for index, line in enumerate(lines):
        visible_line = line if line else "_"
        cv2.putText(
            frame,
            cv_text(visible_line),
            (margin, start_y + index * line_height),
            font,
            scale,
            (255, 255, 255),
            thickness,
        )


def draw_header(
    frame,
    current_letter,
    confidence,
    hand_count,
    cooldown_left,
    last_action,
    current_gesture="",
    gesture_confidence=0.0,
    motion_score=0.0,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    draw_panel(frame, top=True, height=124)

    letter_text = current_letter if current_letter else "-"
    cv2.putText(
        frame,
        cv_text(f"Letra atual: {letter_text}"),
        (24, 38),
        font,
        0.92,
        (255, 255, 255),
        2,
    )

    confidence_text = f"{confidence * 100:.0f}%" if current_letter else "-"
    gesture_text = current_gesture if current_gesture else "-"
    gesture_status = f"Movimento: {gesture_text} ({gesture_confidence * 100:.0f}%)"
    cv2.putText(frame, cv_text(gesture_status), (24, 72), font, 0.58, (255, 255, 255), 2)

    status = (
        f"Maos: {hand_count} | Letra conf: {confidence_text} | "
        f"Mov: {motion_score:.3f} | Cooldown: {cooldown_left:.1f}s | Acao: {last_action or '-'}"
    )
    cv2.putText(frame, cv_text(status), (24, 106), font, 0.52, (180, 220, 255), 2)


def apply_action(text_history, action, letter=None):
    if action == "letter" and letter:
        return text_history + letter
    if action == "gesture" and letter:
        base = text_history.rstrip()
        if base:
            return f"{base} {letter} "
        return f"{letter} "
    if action == "space":
        if text_history.endswith(" "):
            return text_history
        return text_history + " "
    if action == "backspace":
        return text_history[:-1]
    return text_history


def main():
    args = parse_args()
    metadata, labels = load_labels(args.labels)
    model = load_model(args.model)
    k = args.k or int(metadata.get("k", 5))
    dynamic_model, dynamic_metadata, dynamic_labels = load_dynamic_resources(args)
    dynamic_k = int(dynamic_metadata.get("k", 5)) if dynamic_metadata else 5
    dynamic_sequence_length = (
        int(dynamic_metadata.get("sequence_length", DEFAULT_SEQUENCE_LENGTH))
        if dynamic_metadata
        else DEFAULT_SEQUENCE_LENGTH
    )
    if args.movement_threshold is not None:
        movement_threshold = args.movement_threshold
    elif dynamic_metadata:
        movement_threshold = float(dynamic_metadata.get("movement_threshold", 0.015))
    else:
        movement_threshold = 0.015

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Nao foi possivel abrir a camera {args.camera}.")

    text_history = ""
    current_letter = ""
    current_confidence = 0.0
    current_gesture = ""
    current_gesture_confidence = 0.0
    current_motion_score = 0.0
    last_action = ""
    last_action_time = 0.0
    last_timestamp_ms = 0
    dynamic_buffer = deque(maxlen=dynamic_sequence_length)

    hands = create_hand_landmarker(
        args.hand_model,
        running_mode=RUNNING_MODE_VIDEO,
        num_hands=2,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            hand_landmarks_list = detect_video(hands, frame, timestamp_ms)
            hand_count = len(hand_landmarks_list)

            for hand_landmarks in hand_landmarks_list:
                draw_hand_landmarks(frame, hand_landmarks)

            now = time.time()
            cooldown_left = max(0.0, args.cooldown - (now - last_action_time))
            dynamic_buffer.append(dynamic_frame_features(hand_landmarks_list))
            current_gesture = ""
            current_gesture_confidence = 0.0
            current_motion_score = 0.0
            moving_enough = False

            if hand_count == 1:
                features = normalize_landmarks(hand_landmarks_list[0])
                current_letter, current_confidence = predict_letter(model, labels, features, k)
            else:
                current_letter = ""
                current_confidence = 0.0

            if dynamic_model and len(dynamic_buffer) == dynamic_sequence_length:
                dynamic_frames = np.array(dynamic_buffer, dtype=np.float32)
                current_motion_score = motion_score_from_frames(dynamic_frames)
                dynamic_presence = presence_ratio_from_frames(dynamic_frames)
                moving_enough = (
                    current_motion_score >= movement_threshold
                    and dynamic_presence >= args.min_dynamic_presence
                )

                if moving_enough:
                    dynamic_features = sequence_feature_from_frames(
                        dynamic_frames,
                        dynamic_sequence_length,
                    )
                    current_gesture, current_gesture_confidence = predict_gesture(
                        dynamic_model,
                        dynamic_labels,
                        dynamic_features,
                        dynamic_k,
                    )

            if cooldown_left <= 0.0:
                if (
                    dynamic_model
                    and current_gesture
                    and current_gesture_confidence >= args.dynamic_threshold
                    and moving_enough
                ):
                    text_history = apply_action(text_history, "gesture", current_gesture)
                    last_action = f"mov:{current_gesture}"
                    last_action_time = now
                    dynamic_buffer.clear()
                elif hand_count == 1 and current_letter and not moving_enough:
                    text_history = apply_action(text_history, "letter", current_letter)
                    last_action = f"+{current_letter}"
                    last_action_time = now
                elif hand_count == 0:
                    new_history = apply_action(text_history, "space")
                    if new_history != text_history:
                        text_history = new_history
                        last_action = "espaco"
                        last_action_time = now
                elif hand_count >= 2 and not moving_enough:
                    text_history = apply_action(text_history, "backspace")
                    last_action = "apagar"
                    last_action_time = now

            cooldown_left = max(0.0, args.cooldown - (time.time() - last_action_time))
            draw_header(
                frame,
                current_letter,
                current_confidence,
                hand_count,
                cooldown_left,
                last_action,
                current_gesture,
                current_gesture_confidence,
                current_motion_score,
            )
            draw_history(frame, text_history)

            cv2.imshow("Tradutor de Libras - Tempo Real", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                text_history = ""
                last_action = "limpar"
                last_action_time = time.time()
    finally:
        hands.close()

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
