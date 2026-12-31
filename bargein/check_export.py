"""Check whether serialising the network changes real playback decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import ASSETS
from .data import calls
from .evaluate import load_net
from .features import extract
from .policy import evidence, stops
from .runtime import Stream


@torch.inference_mode()
def verify(root, run, assets):
    torch.set_num_threads(1)
    net = load_net(run, "duplex")
    stream = Stream(assets)
    count = frames = markers = 0
    peak = 0.0
    for kind in ("farend_singletalk", "doubletalk"):
        for call in calls(root, "test", kind):
            stream.reset()
            x = call.audio
            p = net(torch.from_numpy(extract(x))[None])[0].sigmoid().numpy()
            # Deliberately break 160-sample frame alignment at callback boundaries.
            events = [d for i in range(0, len(x), 511) for d in stream.push(x[i : i + 511])]
            stream.finish()
            diff = abs(np.array([d.score for d in events]) - p)
            peak = max(peak, float(diff.max()))
            expected = [10 * h for h in stops(evidence(p), stream.threshold)]
            actual = [d.elapsed_ms for d in events if d.stop]
            if actual != expected:
                raise RuntimeError(f"Stop timestamps changed on {call.session}")
            count += 1
            frames += len(events)
            markers += len(actual)
    return dict(pairs=count, frames=frames, matched_stops=markers, maximum_score_error=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, default=Path("results"))
    parser.add_argument("--model", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(verify(args.data, args.run, args.model), indent=2)
    print(summary)
    args.output.write_text(summary + "\n")
