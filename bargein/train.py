"""Fit matched microphone-only and reference-aware networks on the same scenes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .data import training_clips
from .features import DIM, MIC_DIM, extract
from .model import Detector


def render(root, count, seed):
    x = np.empty((count, 240, DIM), np.float32)
    y = np.empty((count, 240), np.float32)
    for i, (audio, target) in enumerate(training_clips(root, count, seed)):
        x[i], y[i] = extract(audio), target
    return torch.from_numpy(x), torch.from_numpy(y)


def fit(run, name, x, y, epochs, seed):
    torch.manual_seed(seed)
    net = Detector(x.size(2))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    for epoch in range(epochs):
        start = perf_counter()
        total = 0
        for ids in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True)
            logits = net(x[ids])
            loss = F.binary_cross_entropy_with_logits(
                logits[:, 35:], y[ids, 35:], pos_weight=y.new_tensor(3.0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
            total += loss.item() * len(ids)
        schedule.step()
        record = dict(
            model=name,
            epoch=epoch + 1,
            loss=round(total / len(x), 6),
            seconds=round(perf_counter() - start, 2),
        )
        print(json.dumps(record), flush=True)
        with (run / "history.jsonl").open("a") as out:
            print(json.dumps(record), file=out)
    np.savez_compressed(run / f"{name}.npz", **{k: v.numpy() for k, v in net.state_dict().items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--scenes", type=int, default=3072)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config = dict(
        seed=args.seed,
        scenes=args.scenes,
        epochs=args.epochs,
        torch=torch.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
    )
    (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    x, y = render(args.data, args.scenes, args.seed)
    print("Positive frame fraction", y.mean().item(), flush=True)
    fit(args.run, "duplex", x, y, args.epochs, args.seed)
    fit(args.run, "mic", x[:, :, :MIC_DIM], y, args.epochs, args.seed)


if __name__ == "__main__":
    main()
