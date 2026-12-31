"""Check source identity, split isolation, file integrity and signal quality."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import RATE
from .data import calls, words
from .fetch import ARCHIVE, DIGEST, checksum, manifest


def check_splits(records):
    sessions, fingerprints = {}, {}
    for split, name, digest in records:
        identifier = name.split("_farend_singletalk")[0].split("_doubletalk")[0]
        if sessions.setdefault(identifier, split) != split:
            raise ValueError(f"Session appears in multiple splits: {identifier}")
        if fingerprints.setdefault(digest, split) != split:
            raise ValueError(f"Waveform appears in multiple splits: {name}")
    return len(sessions), len(fingerprints)


def audit(root):
    records = list(manifest())
    n, unique = check_splits(records)
    if checksum(root / ARCHIVE) != DIGEST:
        raise ValueError("Check Speech Commands archive")
    for _, name, digest in records:
        if checksum(root / "aec" / name) != digest:
            raise ValueError(f"Check {name}")
    report = dict(sessions=n, aec_files=len(records), distinct_waveforms=unique)
    speakers = set()
    for split in ["fit", "calibration", "test"]:
        speech = list(words(root, split))
        ids = {w.speaker for w in speech}
        if speakers.intersection(ids):
            raise ValueError("Speaker overlap across splits")
        speakers.update(ids)
        clips = list(calls(root, split))
        if split == "test":
            clips.extend(calls(root, split, "doubletalk"))
        if any(
            not np.isfinite(c.audio).all() or np.any(np.max(abs(c.audio), axis=0) == 0)
            for c in clips
        ):
            raise ValueError("Found an invalid channel")
        report[split] = dict(
            sessions=len({c.session for c in clips}),
            pairs=len(clips),
            seconds=round(sum(len(c.audio) for c in clips) / RATE, 2),
            eligible_words=len(speech),
            eligible_speakers=len(ids),
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(audit(args.data), indent=2)
    print(summary)
    args.output.write_text(summary + "\n")
