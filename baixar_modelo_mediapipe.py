import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

from src.model_paths import DEFAULT_HAND_LANDMARKER_MODEL, HAND_LANDMARKER_URL


def download_file(url, destination, timeout=30):
    curl = shutil.which("curl")
    temp_destination = destination.with_suffix(destination.suffix + ".tmp")
    if temp_destination.exists():
        temp_destination.unlink()

    if curl:
        subprocess.run(
            [
                curl,
                "-L",
                "--fail",
                "--connect-timeout",
                str(timeout),
                "--max-time",
                "180",
                "-o",
                str(temp_destination),
                url,
            ],
            check=True,
        )
        temp_destination.replace(destination)
        return

    with urlopen(url, timeout=timeout) as response:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with temp_destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break

                output.write(chunk)
                downloaded += len(chunk)

                if total:
                    percent = downloaded / total * 100
                    print(f"\rProgresso: {percent:5.1f}%", end="", flush=True)

    if total:
        print()

    temp_destination.replace(destination)


def main():
    destination = Path(DEFAULT_HAND_LANDMARKER_MODEL)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        print(f"Modelo do MediaPipe ja existe em: {destination}")
        return

    print("Baixando modelo oficial do MediaPipe Hands...", flush=True)
    download_file(HAND_LANDMARKER_URL, destination)
    print(f"Modelo salvo em: {destination}")


if __name__ == "__main__":
    main()
