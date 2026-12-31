"""Download only the source files in the reproducible speech and echo benchmark."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from . import ASSETS

VERSION = "8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac"
ECHO = f"https://media.githubusercontent.com/media/microsoft/AEC-Challenge/{VERSION}/datasets/real/"
COMMANDS = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
ARCHIVE = "mini_speech_commands.zip"
DIGEST = "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"


def manifest():
    for line in (ASSETS / "aec.tsv").read_text().splitlines():
        split, filename, digest = line.split("\t")
        yield split, filename, digest


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obtain(item):
    path, url, expected = item
    if path.exists():
        if checksum(path) != expected:
            raise ValueError(f"Unexpected data in {path}. Move it aside before re-downloading.")
        return
    temp = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=120) as response, temp.open("wb") as out:
        for block in iter(lambda: response.read(1048576), b""):
            out.write(block)
    if checksum(temp) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    root = args.data
    (root / "aec").mkdir(parents=True, exist_ok=True)
    obtain((root / ARCHIVE, COMMANDS, DIGEST))
    files = [(root / "aec" / name, ECHO + quote(name), digest) for _, name, digest in manifest()]
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(obtain, files), 1):
            if i % 20 == 0 or i == len(files):
                print(f"{i}/{len(files)} echo files verified", flush=True)


if __name__ == "__main__":
    main()
