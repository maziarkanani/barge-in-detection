"""Measure the shipped ONNX model including DSP, buffering and decision logic."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from . import ASSETS, HOP
from .data import calls
from .runtime import Stream


def benchmark(root, assets, count):
    stream = Stream(assets)
    elapsed = []
    clips = list(calls(root, "test"))
    for _ in range(100):
        stream.push(clips[0].audio[:HOP])
    for call in clips[:count]:
        stream.reset()
        for block in call.audio.reshape(-1, HOP, 2):
            start = perf_counter_ns()
            stream.push(block)
            elapsed.append(perf_counter_ns() - start)
    ms = np.array(elapsed) / 1e6
    return dict(
        python=platform.python_version(),
        platform=platform.system(),
        machine=platform.machine(),
        onnxruntime=ort.__version__,
        threads=1,
        calls=len(clips[:count]),
        frames=len(ms),
        frame_ms=10,
        p50_ms=round(float(np.median(ms)), 4),
        p95_ms=round(float(np.percentile(ms, 95)), 4),
        p99_ms=round(float(np.percentile(ms, 99)), 4),
        rtf=round(float(ms.mean() / 10), 5),
        overruns=int(sum(ms > 10)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=ASSETS)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(benchmark(args.data, args.model, args.calls), indent=2)
    print(summary)
    args.output.write_text(summary + "\n")
