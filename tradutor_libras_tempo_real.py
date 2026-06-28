import argparse
import json
import time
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


DEFAULT_MODEL_PATH = Path("modelo/libras_knn.xml")
DEFAULT_LABELS_PATH = Path("modelo/labels.json")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tradutor de Libras em tempo real para sinais estaticos do alfabeto."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, type=Path)
    parser.add_argument("--hand-model", default=DEFAULT_HAND_LANDMARKER_MODEL, type=Path)
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--cooldown", default=2.0, type=float)
    parser.add_argument("--k", default=None, type=int)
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


def predict_letter(model, labels, features, k):
    sample = np.array(features, dtype=np.float32).reshape(1, -1)
    _, results, neighbors, _ = model.findNearest(sample, k)

    predicted_id = int(results[0][0])
    letter = labels[predicted_id] if 0 <= predicted_id < len(labels) else "?"

    neighbor_ids = [int(value) for value in neighbors.reshape(-1)]
    votes = neighbor_ids.count(predicted_id)
    confidence = votes / max(1, len(neighbor_ids))

    return letter, confidence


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
            visible_line,
            (margin, start_y + index * line_height),
            font,
            scale,
            (255, 255, 255),
            thickness,
        )


def draw_header(frame, current_letter, confidence, hand_count, cooldown_left, last_action):
    font = cv2.FONT_HERSHEY_SIMPLEX
    draw_panel(frame, top=True, height=94)

    letter_text = current_letter if current_letter else "-"
    cv2.putText(
        frame,
        f"Letra atual: {letter_text}",
        (24, 38),
        font,
        0.92,
        (255, 255, 255),
        2,
    )

    if current_letter:
        confidence_text = f"{confidence * 100:.0f}%"
    else:
        confidence_text = "-"

    status = (
        f"Maos: {hand_count} | Confianca: {confidence_text} | "
        f"Cooldown: {cooldown_left:.1f}s | Acao: {last_action or '-'}"
    )
    cv2.putText(frame, status, (24, 74), font, 0.58, (180, 220, 255), 2)


def apply_action(text_history, action, letter=None):
    if action == "letter" and letter:
        return text_history + letter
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

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Nao foi possivel abrir a camera {args.camera}.")

    text_history = ""
    current_letter = ""
    current_confidence = 0.0
    last_action = ""
    last_action_time = 0.0
    last_timestamp_ms = 0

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

            if hand_count == 1:
                features = normalize_landmarks(hand_landmarks_list[0])
                current_letter, current_confidence = predict_letter(model, labels, features, k)
            else:
                current_letter = ""
                current_confidence = 0.0

            if cooldown_left <= 0.0:
                if hand_count == 1 and current_letter:
                    text_history = apply_action(text_history, "letter", current_letter)
                    last_action = f"+{current_letter}"
                    last_action_time = now
                elif hand_count == 0:
                    new_history = apply_action(text_history, "space")
                    if new_history != text_history:
                        text_history = new_history
                        last_action = "espaco"
                        last_action_time = now
                elif hand_count >= 2:
                    text_history = apply_action(text_history, "backspace")
                    last_action = "apagar"
                    last_action_time = now

            cooldown_left = max(0.0, args.cooldown - (time.time() - last_action_time))
            draw_header(frame, current_letter, current_confidence, hand_count, cooldown_left, last_action)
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
