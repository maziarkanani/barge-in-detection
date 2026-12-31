"""Log spectra, delay tracking and a reference-conditioned energy residual."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

from . import HOP

# 50 Hz bins, excluding DC. Narrower bands below 1 kHz.
BINS = np.array([1, 3, 5, 7, 10, 14, 19, 25, 32, 40, 50, 62, 76, 93, 112, 134])
WINDOW = np.hanning(2 * HOP).astype(np.float32)
AVERAGE = 50
LAGS = 26
HISTORY = 2 * (AVERAGE - 1) + LAGS - 1
MIC_DIM = 2 * len(BINS)
DIM = 5 * len(BINS) + 4


def spectrum(audio):
    """One trailing 20 ms window per 10 ms hop, channels [microphone, loopback]."""
    x = np.pad(audio, ((HOP, 0), (0, 0)))
    frames = sliding_window_view(x, len(WINDOW), axis=0)[::HOP]
    p = np.abs(rfft(frames * WINDOW, axis=-1)) ** 2 / (HOP**2)
    return 10 * np.log10(np.add.reduceat(p, BINS, axis=2) + 1e-10)


def average(x):
    before = np.zeros_like(x[:1])
    s = np.concatenate((before, np.cumsum(x, axis=0, dtype=np.float64)))
    counts = np.minimum(np.arange(1, len(x) + 1), AVERAGE)
    lag = np.maximum(0, np.arange(1, len(x) + 1) - AVERAGE)
    return ((s[1:] - s[lag]) / counts[:, None]).astype(np.float32)


def features(bands):
    mic, ref = bands[:, 0], bands[:, 1]
    dm, dr = mic - average(mic), ref - average(ref)

    # Estimate lag from the past half second of spectral changes. Looking only
    # at instantaneous similarity would let a new voice pull the alignment away.
    def unit(x):
        return x / np.sqrt((x * x).sum(axis=1, keepdims=True) + 1)

    lags = np.pad(unit(dr), ((LAGS - 1, 0), (0, 0)))
    bank = sliding_window_view(lags, LAGS, axis=0)[:, :, ::-1]
    similarity = np.einsum("tb,tbl->tl", unit(dm), bank)
    history = average(similarity)
    peak = np.argmax(history, axis=1)
    t = np.arange(len(peak))
    aligned = dr[np.maximum(t - peak, 0)]
    residual = dm - aligned
    cues = np.column_stack(
        (similarity[t, peak], history[t, peak], similarity.max(axis=1), residual.mean(axis=1) / 12)
    )
    return np.concatenate(
        ((mic + 55) / 20, dm / 12, (ref + 55) / 20, dr / 12, residual / 12, cues), axis=1
    ).astype(np.float32)


def extract(audio):
    return features(spectrum(audio))
