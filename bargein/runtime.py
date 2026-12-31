"""Bounded-state CPU inference. No torch import or session data on disk."""

import json
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort

from . import ASSETS, HOP
from .features import BINS, HISTORY, features, spectrum
from .policy import Gate


@dataclass(frozen=True)
class Decision:
    elapsed_ms: int
    score: float
    stop: bool


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Stream:
    """Pass sample-synchronous [microphone, loopback] blocks at 16 kHz."""

    def __init__(self, directory=ASSETS, threshold=None):
        self.engine = session(directory / "step.onnx")
        if threshold is None:
            threshold = json.loads((directory / "operating_point.json").read_text())["threshold"]
        if not 0 <= threshold <= 1:
            raise ValueError("Expected a threshold in [0, 1]")
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.pending = np.empty((0, 2), np.float32)
        self.previous = np.zeros((HOP, 2), np.float32)
        self.bands = np.empty((0, 2, len(BINS)), np.float32)
        self.state = np.zeros(self.engine.get_inputs()[1].shape, dtype=np.float32)
        self.gate = Gate(self.threshold)
        self.closed = False

    def push(self, audio):
        if self.closed:
            raise RuntimeError("Call reset() before starting another call")
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite audio with shape [samples, 2]")
        x = np.concatenate((self.pending, x))
        n = len(x) // HOP * HOP
        self.pending = x[n:].copy()
        if n == 0:
            return []
        # Preserve one hop for the first overlapping FFT, then the bounded
        # spectral history required by the two trailing moving averages.
        seq = np.concatenate((self.previous, x[:n]))
        spectra = spectrum(seq)[1:]
        self.previous = x[n - HOP : n].copy()
        bands = np.concatenate((self.bands, spectra))
        rows = features(bands)[len(self.bands) :]
        self.bands = bands[-HISTORY:].copy()
        decisions = []
        for row in rows:
            out, self.state = self.engine.run(
                None, {"features": row[None, None], "memory": self.state}
            )
            score = float(out[0])
            event = self.gate.update(score)
            decisions.append(Decision(self.gate.index * 10, score, event))
        return decisions

    def finish(self):
        """Keep only complete frames. A partial hop cannot trigger a stop."""
        self.closed = True
        discarded = len(self.pending)
        self.pending = self.pending[:0].copy()
        return discarded
