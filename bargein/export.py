"""Export the trained causal network and verify against full-sequence PyTorch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import ASSETS
from .evaluate import load_net
from .features import DIM
from .model import CONTEXT, WIDTH, Step
from .runtime import session


def export(run, out):
    torch.set_num_threads(1)
    net = load_net(run, "duplex")
    step = Step(net).eval()
    mem = torch.zeros(1, WIDTH, CONTEXT - 1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "step.onnx"
    # The streaming contract is fixed at one frame per call.
    options = {}
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 6):
        options["dynamo"] = False
    torch.onnx.export(
        step,
        (torch.zeros(1, 1, DIM), mem),
        str(path),
        input_names=["features", "memory"],
        output_names=["score", "next_memory"],
        opset_version=17,
        **options,
    )
    engine = session(path)
    x = np.random.default_rng(42).standard_normal((1, 240, DIM), dtype=np.float32)
    expected = net(torch.from_numpy(x)).sigmoid().detach().numpy()[0]
    state = mem.numpy()
    scores = []
    for frame in x[0]:
        p, state = engine.run(None, {"features": frame[None, None], "memory": state})
        scores.append(p.item())
    np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=2e-6)
    report = json.loads((run / "scores.json").read_text())
    settings = dict(
        threshold=report["thresholds"]["duplex"],
        parameters=sum(p.numel() for p in net.parameters()),
        state_floats=mem.numel(),
        max_error=float(np.max(np.abs(scores - expected))),
    )
    (out / "operating_point.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=ASSETS)
    args = parser.parse_args()
    export(args.run, args.out)
