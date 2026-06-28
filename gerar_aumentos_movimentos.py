import argparse
import json
import random
from pathlib import Path

from src.video_features import (
    augment_video_frames,
    iter_video_files,
    label_from_video_path,
    random_augmentation_params,
    read_video_frames,
    slugify_label,
    write_video,
)


DEFAULT_INPUT_DIR = Path("archive/mov")
DEFAULT_OUTPUT_DIR = Path("archive/mov_aug")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gera videos artificiais para gestos dinamicos em Libras."
    )
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR, type=Path)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, type=Path)
    parser.add_argument("--variacoes", default=40, type=int)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Pasta de movimentos nao encontrada: {args.input_dir}")

    videos = list(iter_video_files(args.input_dir))
    if not videos:
        raise SystemExit(f"Nenhum video encontrado em: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    manifest = {"videos": []}

    for video_path in videos:
        label = label_from_video_path(video_path)
        slug = slugify_label(label)
        frames, fps = read_video_frames(video_path)

        print(f"Gerando {args.variacoes} variacoes para: {label}")
        for index in range(1, args.variacoes + 1):
            params = random_augmentation_params(rng)
            seed = rng.randint(0, 2**31 - 1)
            augmented_frames = augment_video_frames(frames, params, seed)

            output_path = args.output_dir / slug / f"{slug}_aug_{index:03d}.mp4"
            write_video(output_path, augmented_frames, fps)

            manifest["videos"].append(
                {
                    "path": str(output_path),
                    "label": label,
                    "source": str(video_path),
                    "params": params,
                }
            )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Manifesto salvo em: {manifest_path}")
    print(f"Total de videos gerados: {len(manifest['videos'])}")


if __name__ == "__main__":
    main()
