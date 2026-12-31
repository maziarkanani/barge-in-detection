"""One timestamp convention for the offline benchmark and the live stream."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

WARMUP = 50
STREAK = 3
HOLDOFF = 100
DEADLINE = 25


def evidence(raw):
    """Minimum of the last three scores. Suppress the initial 500 ms."""
    x = np.pad(raw, (STREAK - 1, 0), constant_values=-np.inf)
    out = sliding_window_view(x, STREAK).min(axis=1)
    out[:WARMUP] = -np.inf
    return out


def stops(scores, threshold):
    last = -HOLDOFF
    for i in np.flatnonzero(scores >= threshold):
        if i - last >= HOLDOFF:
            yield int(i) + 1  # elapsed hops at the end of the triggering frame
            last = i


def minutes(traces):
    return sum(max(0, len(s) - WARMUP) for s in traces) / 6000


def calibrate(traces, budget):
    """Lowest observed cutoff satisfying the replayed false-stop budget."""
    if budget < 0 or not minutes(traces):
        raise ValueError("Check calibration duration and budget")
    limit = int(budget * minutes(traces))
    levels = np.unique(np.concatenate([s[WARMUP:] for s in traces]))
    levels = np.append(levels, np.nextafter(levels[-1], np.float32(np.inf)))
    lo, hi = 0, len(levels) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        n = sum(sum(1 for _ in stops(s, levels[mid])) for s in traces)
        if n > limit:
            lo = mid + 1
        else:
            hi = mid
    return float(levels[lo])


class Gate:
    def __init__(self, threshold):
        self.threshold = threshold
        self.last = -HOLDOFF
        self.index = self.streak = 0

    def update(self, score):
        self.index += 1
        self.streak = self.streak + 1 if score >= self.threshold else 0
        if self.index > WARMUP and self.streak >= STREAK and self.index - self.last >= HOLDOFF:
            self.last = self.index
            return True
        return False
