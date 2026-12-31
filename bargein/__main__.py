"""Find possible playback interruptions in synchronised mic and loopback WAV files."""

import argparse
import csv
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .data import read
from .fetch import ECHO, manifest, obtain
from .runtime import Stream


def demo_files(root):
    """First fixed-position test session, with and without a local speaker."""
    cache = root / "aec"
    cache.mkdir(parents=True, exist_ok=True)
    records = {name: digest for group, name, digest in manifest() if group == "test"}
    session = next(iter(records)).split("_farend_singletalk")[0]
    for scene in ["farend_singletalk", "doubletalk"]:
        paths = []
        for source in ["mic", "lpb"]:
            name = f"{session}_{scene}_{source}.wav"
            path = cache / name
            obtain((path, ECHO + quote(name), records[name]))
            paths.append(path)
        yield scene, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", metavar="WAV")
    parser.add_argument(
        "--demo", action="store_true", help="Fetch four public test WAVs from Microsoft"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--csv", type=Path, help="New file for per-hop decisions")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if (args.demo and args.files) or (not args.demo and len(args.files) != 2):
        parser.error("Pass --demo or two files in order: microphone.wav loopback.wav")
    stream = Stream(threshold=args.threshold)
    pairs = demo_files(args.data) if args.demo else [("input", args.files)]
    rows = []
    for label, (mic, ref) in pairs:
        m, r = read(mic), read(ref)
        n = min(len(m), len(r))
        stream.reset()
        decisions = []
        for i in range(0, n, 1600):
            end = min(i + 1600, n)
            decisions.extend(stream.push(np.column_stack((m[i:end], r[i:end]))))
        stream.finish()
        stops = [d.elapsed_ms for d in decisions if d.stop]
        print(f"{label}  {len(decisions) / 100:.2f} s  stops (ms) {stops}")
        rows.extend((label, d.elapsed_ms, d.score, int(d.stop)) for d in decisions)
    if args.csv:
        with args.csv.open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["case", "elapsed_ms", "score", "stop"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
