import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.mediapipe_hands import (
    DEFAULT_HAND_LANDMARKER_MODEL,
    RUNNING_MODE_IMAGE,
    create_hand_landmarker,
    detect_image,
)
from src.video_features import (
    DEFAULT_SEQUENCE_LENGTH,
    dynamic_feature_size,
    dynamic_frame_features,
    iter_video_files,
    label_from_video_path,
    load_augmentation_manifest,
    motion_score_from_frames,
    presence_ratio_from_frames,
    read_video_frames,
    sequence_feature_from_frames,
)


DEFAULT_MOV_DIR = Path("archive/mov")
DEFAULT_AUG_DIR = Path("archive/mov_aug")
DEFAULT_MODEL_DIR = Path("modelo")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina um modelo temporal para gestos dinamicos em Libras."
    )
    parser.add_argument("--mov-dir", default=DEFAULT_MOV_DIR, type=Path)
    parser.add_argument("--aug-dir", default=DEFAULT_AUG_DIR, type=Path)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path)
    parser.add_argument("--model-name", default="libras_movimentos_knn.xml")
    parser.add_argument("--labels-name", default="movimentos_labels.json")
    parser.add_argument("--hand-model", default=DEFAULT_HAND_LANDMARKER_MODEL, type=Path)
    parser.add_argument("--sequence-length", default=DEFAULT_SEQUENCE_LENGTH, type=int)
    parser.add_argument("--k", default=5, type=int)
    parser.add_argument("--test-ratio", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--min-presence-ratio", default=0.45, type=float)
    parser.add_argument("--min-detection-confidence", default=0.5, type=float)
    return parser.parse_args()


def collect_videos(mov_dir, aug_dir):
    items = []
    for video_path in iter_video_files(mov_dir):
        items.append((video_path, label_from_video_path(video_path), "original"))

    manifest_labels = load_augmentation_manifest(aug_dir)
    for video_path in iter_video_files(aug_dir):
        label = label_from_video_path(video_path, manifest_labels=manifest_labels)
        items.append((video_path, label, "aumentado"))

    return items


def extract_video_features(video_path, detector, sequence_length, min_presence_ratio):
    frames, _ = read_video_frames(video_path)
    frame_features = []

    for frame in frames:
        hands = detect_image(detector, frame)
        frame_features.append(dynamic_frame_features(hands))

    presence_ratio = presence_ratio_from_frames(frame_features)
    motion_score = motion_score_from_frames(frame_features)
    if presence_ratio < min_presence_ratio:
        return None, {
            "frames": len(frames),
            "presence_ratio": presence_ratio,
            "motion_score": motion_score,
            "status": "ignorado_sem_mao_suficiente",
        }

    feature = sequence_feature_from_frames(frame_features, sequence_length)
    return feature, {
        "frames": len(frames),
        "presence_ratio": presence_ratio,
        "motion_score": motion_score,
        "status": "ok",
    }


def split_samples(features, targets, labels, test_ratio, seed):
    rng = random.Random(seed)
    train_indexes = []
    test_indexes = []

    for label_id in range(len(labels)):
        indexes = [index for index, target in enumerate(targets) if target == label_id]
        rng.shuffle(indexes)
        if len(indexes) >= 5:
            test_count = max(1, int(round(len(indexes) * test_ratio)))
        else:
            test_count = 0

        test_indexes.extend(indexes[:test_count])
        train_indexes.extend(indexes[test_count:])

    if not test_indexes:
        return features, targets, np.empty((0, features.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int32)

    return (
        features[train_indexes],
        targets[train_indexes],
        features[test_indexes],
        targets[test_indexes],
    )


def evaluate(model, x_test, y_test, labels, k):
    if len(x_test) == 0:
        print("Sem amostras suficientes para separar teste.")
        return None

    _, predictions, _, _ = model.findNearest(x_test, k)
    predictions = predictions.reshape(-1).astype(np.int32)
    accuracy = float(np.mean(predictions == y_test))
    print(f"Acuracia artificial no teste: {accuracy * 100:.2f}% ({len(y_test)} amostras)")

    for expected_id, predicted_id in zip(y_test, predictions):
        if expected_id != predicted_id:
            print(f"  Confusao: {labels[int(expected_id)]} -> {labels[int(predicted_id)]}")

    return accuracy


def main():
    args = parse_args()
    videos = collect_videos(args.mov_dir, args.aug_dir)
    if not videos:
        raise SystemExit("Nenhum video encontrado. Coloque os arquivos em archive/mov.")

    labels = sorted({label for _, label, _ in videos})
    label_to_id = {label: index for index, label in enumerate(labels)}
    print("Gestos encontrados:", ", ".join(labels))
    print("Aviso: com 1 video original por gesto, a acuracia e apenas um sinal tecnico.")

    detector = create_hand_landmarker(
        args.hand_model,
        running_mode=RUNNING_MODE_IMAGE,
        num_hands=2,
        min_detection_confidence=args.min_detection_confidence,
    )

    features = []
    targets = []
    stats = []
    try:
        for video_path, label, origin in videos:
            feature, info = extract_video_features(
                video_path,
                detector,
                args.sequence_length,
                args.min_presence_ratio,
            )
            info.update({"path": str(video_path), "label": label, "origin": origin})
            stats.append(info)

            if feature is None:
                print(f"Ignorado: {video_path} ({info['presence_ratio']:.2f} com mao)")
                continue

            features.append(feature)
            targets.append(label_to_id[label])
            print(
                f"OK: {label} | {origin} | mao {info['presence_ratio']:.2f} | "
                f"mov {info['motion_score']:.4f} | {video_path}"
            )
    finally:
        detector.close()

    if not features:
        raise SystemExit("Nenhum video gerou landmarks suficientes para treinar.")

    x = np.vstack(features).astype(np.float32)
    y = np.array(targets, dtype=np.int32)
    expected_size = dynamic_feature_size(args.sequence_length)
    if x.shape[1] != expected_size:
        raise SystemExit(f"Tamanho inesperado das features: {x.shape[1]} != {expected_size}")

    x_train, y_train, x_test, y_test = split_samples(x, y, labels, args.test_ratio, args.seed)
    if len(x_train) == 0:
        raise SystemExit("Nao ha amostras suficientes para treino.")

    print(f"Treinando KNN temporal com {len(x_train)} amostras...")
    model = cv2.ml.KNearest_create()
    model.setDefaultK(args.k)
    model.setIsClassifier(True)
    model.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    accuracy = evaluate(model, x_test, y_test, labels, args.k)

    motion_scores = [item["motion_score"] for item in stats if item["status"] == "ok"]
    if motion_scores:
        movement_threshold = max(0.008, float(np.percentile(motion_scores, 20) * 0.45))
    else:
        movement_threshold = 0.015

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / args.model_name
    labels_path = args.model_dir / args.labels_name
    model.save(str(model_path))

    metadata = {
        "labels": labels,
        "label_to_id": label_to_id,
        "feature_size": expected_size,
        "frame_size": int(x.shape[1] / args.sequence_length / 2),
        "sequence_length": args.sequence_length,
        "k": args.k,
        "accuracy": accuracy,
        "movement_threshold": movement_threshold,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mov_dir": str(args.mov_dir),
        "aug_dir": str(args.aug_dir),
        "stats": stats,
    }
    labels_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"Modelo de movimentos salvo em: {model_path}")
    print(f"Labels de movimentos salvos em: {labels_path}")
    print(f"Limiar de movimento sugerido: {movement_threshold:.4f}")


if __name__ == "__main__":
    main()
