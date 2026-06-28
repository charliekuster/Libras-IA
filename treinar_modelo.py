import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.hand_features import FEATURE_SIZE, extract_features_from_bgr, iter_image_files, load_image_bgr
from src.mediapipe_hands import (
    DEFAULT_HAND_LANDMARKER_MODEL,
    RUNNING_MODE_IMAGE,
    create_hand_landmarker,
)


DEFAULT_DATA_DIR = Path("archive")
DEFAULT_MODEL_DIR = Path("modelo")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina um modelo KNN com landmarks do MediaPipe Hands."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, type=Path)
    parser.add_argument("--train-dir", default=None, type=Path)
    parser.add_argument("--test-dir", default=None, type=Path)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path)
    parser.add_argument("--model-name", default="libras_knn.xml")
    parser.add_argument("--labels-name", default="labels.json")
    parser.add_argument("--hand-model", default=DEFAULT_HAND_LANDMARKER_MODEL, type=Path)
    parser.add_argument("--k", default=5, type=int)
    parser.add_argument("--max-por-classe", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--sem-espelhar", action="store_true")
    parser.add_argument("--min-detection-confidence", default=0.5, type=float)
    return parser.parse_args()


def list_labels(split_dir):
    labels = []
    for path in sorted(split_dir.iterdir()):
        if path.is_dir():
            labels.append(path.name.upper())
    return labels


def select_images(label_dir, max_per_class, rng):
    images = list(iter_image_files(label_dir))
    rng.shuffle(images)
    if max_per_class > 0:
        images = images[:max_per_class]
    return images


def extract_split(split_dir, label_to_id, hands, max_per_class, seed, augment_flip=False):
    rng = random.Random(seed)
    features = []
    targets = []
    stats = {}

    for label in sorted(label_to_id):
        label_dir = split_dir / label
        if not label_dir.is_dir():
            continue

        ok = 0
        missed = 0
        images = select_images(label_dir, max_per_class, rng)

        for image_path in images:
            try:
                image = load_image_bgr(image_path)
            except ValueError:
                missed += 1
                continue

            image_variants = [image]
            if augment_flip:
                image_variants.append(cv2.flip(image, 1))

            for image_variant in image_variants:
                sample, _ = extract_features_from_bgr(image_variant, hands)
                if sample is None:
                    missed += 1
                    continue

                features.append(sample)
                targets.append(label_to_id[label])
                ok += 1

        stats[label] = {"ok": ok, "sem_mao": missed, "lidas": len(images)}
        print(f"{split_dir.name}/{label}: {ok} amostras uteis, {missed} ignoradas")

    if not features:
        return np.empty((0, FEATURE_SIZE), dtype=np.float32), np.empty((0,), dtype=np.int32), stats

    return np.vstack(features).astype(np.float32), np.array(targets, dtype=np.int32), stats


def evaluate(model, x_test, y_test, labels, k):
    if len(x_test) == 0:
        print("Sem amostras de teste para avaliar.")
        return None

    _, predictions, _, _ = model.findNearest(x_test, k)
    predictions = predictions.reshape(-1).astype(np.int32)
    accuracy = float(np.mean(predictions == y_test))

    print(f"Acuracia no teste: {accuracy * 100:.2f}% ({len(y_test)} amostras)")

    errors = {}
    for expected_id, predicted_id in zip(y_test, predictions):
        if expected_id == predicted_id:
            continue
        key = (labels[int(expected_id)], labels[int(predicted_id)])
        errors[key] = errors.get(key, 0) + 1

    if errors:
        print("Principais confusoes:")
        for (expected, predicted), count in sorted(errors.items(), key=lambda item: item[1], reverse=True)[:10]:
            print(f"  {expected} -> {predicted}: {count}")

    return accuracy


def main():
    args = parse_args()
    train_dir = args.train_dir or args.data_dir / "train"
    test_dir = args.test_dir or args.data_dir / "test"

    if not train_dir.is_dir():
        raise SystemExit(f"Pasta de treino nao encontrada: {train_dir}")

    labels = list_labels(train_dir)
    if not labels:
        raise SystemExit(f"Nenhuma classe encontrada em: {train_dir}")

    missing_letters = sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - set(labels))
    if missing_letters:
        print("Aviso: a base nao possui amostras para:", ", ".join(missing_letters))

    label_to_id = {label: index for index, label in enumerate(labels)}
    args.model_dir.mkdir(parents=True, exist_ok=True)

    hands = create_hand_landmarker(
        args.hand_model,
        running_mode=RUNNING_MODE_IMAGE,
        num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
    )
    try:
        print("Extraindo landmarks do treino...")
        x_train, y_train, train_stats = extract_split(
            train_dir,
            label_to_id,
            hands,
            args.max_por_classe,
            args.seed,
            augment_flip=not args.sem_espelhar,
        )

        if len(x_train) == 0:
            raise SystemExit("Nenhuma mao foi detectada nas imagens de treino.")

        print(f"Treinando KNN com {len(x_train)} amostras...")
        model = cv2.ml.KNearest_create()
        model.setDefaultK(args.k)
        model.setIsClassifier(True)
        model.train(x_train, cv2.ml.ROW_SAMPLE, y_train)

        accuracy = None
        test_stats = {}
        if test_dir.is_dir():
            print("Extraindo landmarks do teste...")
            x_test, y_test, test_stats = extract_split(
                test_dir,
                label_to_id,
                hands,
                args.max_por_classe,
                args.seed + 1,
                augment_flip=False,
            )
            accuracy = evaluate(model, x_test, y_test, labels, args.k)
        else:
            print(f"Pasta de teste nao encontrada: {test_dir}")
    finally:
        hands.close()

    model_path = args.model_dir / args.model_name
    labels_path = args.model_dir / args.labels_name
    model.save(str(model_path))

    metadata = {
        "labels": labels,
        "label_to_id": label_to_id,
        "feature_size": FEATURE_SIZE,
        "k": args.k,
        "accuracy": accuracy,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_dir": str(train_dir),
        "test_dir": str(test_dir),
        "max_por_classe": args.max_por_classe,
        "train_stats": train_stats,
        "test_stats": test_stats,
    }
    labels_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"Modelo salvo em: {model_path}")
    print(f"Labels salvos em: {labels_path}")


if __name__ == "__main__":
    main()
