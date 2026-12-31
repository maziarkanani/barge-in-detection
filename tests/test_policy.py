import numpy as np
import pytest

from bargein.evaluate import deadline_summary, session_test
from bargein.policy import Gate, calibrate, evidence, stops


@pytest.mark.parametrize("cut", [0.1, 0.4, 0.8])
def test_online_offline_equivalence(cut):
    x = np.random.default_rng(42).random(880)
    gate = Gate(cut)
    online = [i + 1 for i, p in enumerate(x) if gate.update(p)]
    assert online == list(stops(evidence(x), cut))


def test_stops_are_at_frame_end_after_warmup_and_holdoff():
    assert list(stops(evidence(np.ones(254)), 0.9)) == [51, 151, 251]
    spikes = np.zeros(180)
    spikes[60:62] = 1
    spikes[72:75] = 1
    assert list(stops(evidence(spikes), 0.9)) == [75]


def test_calibration_handles_repeated_scores():
    x = np.zeros(6050, dtype=np.float32)
    for begin in (70, 900, 1900):
        x[begin : begin + 4] = 0.75
    x[4000:4004] = 0.9
    traces = [evidence(x)]
    cutoff = calibrate(traces, 2)
    assert list(stops(traces[0], cutoff)) == [4003]
    assert not list(stops(traces[0], calibrate(traces, 0)))


def test_late_and_early_stops_do_not_count():
    result = deadline_summary(np.array([-12, 0, 1, 25, 26, 10000]))
    assert result["early"] == 2
    assert result["detected"] == 2
    assert result["median_ms"] == 130


def test_recording_auc_uses_equal_duration_and_half_credit_for_ties():
    x = np.zeros(1000)
    y = x.copy()
    y[930] = 1
    assert session_test([x], [y], 0.5)["auc"] == 0.5
    y[800] = 1
    assert session_test([x], [y], 0.5)["auc"] == 1.0
