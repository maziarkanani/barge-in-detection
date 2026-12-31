from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from bargein import ASSETS, HOP
from bargein.evaluate import load_net
from bargein.features import DIM, HISTORY, extract
from bargein.model import CONTEXT, WIDTH, Step
from bargein.runtime import Stream

RESULTS = Path(__file__).parents[1] / "results"


@pytest.fixture(scope="module")
def network():
    torch.set_num_threads(1)
    return load_net(RESULTS, "duplex")


def signal():
    rng = np.random.default_rng(61)
    n = 290 * HOP
    ref = rng.standard_normal(n).astype(np.float32) * 0.04
    mic = 0.35 * np.roll(ref, 1274)
    mic[18000:23000] += rng.standard_normal(5000) * 0.1
    return np.stack((mic, ref), axis=1)


def test_graph_is_well_formed():
    onnx.checker.check_model(str(ASSETS / "step.onnx"))


@pytest.mark.parametrize("step", [79, 160, 997, 3200])
def test_buffered_runtime_matches_full_torch(network, step):
    x = signal()
    target = network(torch.from_numpy(extract(x))[None])[0].sigmoid().detach().numpy()
    stream = Stream()
    frames = [d for i in range(0, len(x), step) for d in stream.push(x[i : i + step])]
    assert stream.finish() == 0
    assert len(frames) == len(target)
    assert [f.elapsed_ms for f in frames] == list(range(10, 2910, 10))
    np.testing.assert_allclose([d.score for d in frames], target, atol=5e-6)
    assert len(stream.bands) <= HISTORY


def test_prefix_is_independent_of_future(network):
    original = signal()
    alternate = original.copy()
    alternate[146 * HOP :] = 0
    a, b = (network(torch.tensor(extract(x))[None]) for x in (original, alternate))
    torch.testing.assert_close(a[:, :146], b[:, :146])


def test_layer_state_matches_full_sequence(network):
    x = torch.from_numpy(np.random.default_rng(2).standard_normal((1, 120, DIM), dtype=np.float32))
    mem = torch.zeros(1, WIDTH, CONTEXT - 1)
    step = Step(network)
    preds = []
    with torch.inference_mode():
        for frame in x.split(1, dim=1):
            p, mem = step(frame, mem)
            preds.append(p)
        torch.testing.assert_close(torch.stack(preds, dim=1), network(x).sigmoid())


def test_no_false_stop_on_silence_and_no_padding_at_eof():
    stream = Stream()
    assert not any(d.stop for d in stream.push(np.zeros((16047, 2))))
    assert stream.finish() == 47
    with pytest.raises(RuntimeError):
        stream.push(signal())
    stream.reset()
    assert not stream.push(signal()[:8])
    assert stream.push(signal()[8:160])[0].elapsed_ms == 10


def test_reject_bad_pcm():
    stream = Stream()
    for x in [np.zeros(300), np.zeros((20, 3)), np.full((2, 2), np.nan)]:
        with pytest.raises(ValueError):
            stream.push(x)
