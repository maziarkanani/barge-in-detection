"""Matched insertion trials and a separate test on unmodified two-talker audio."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import HOP
from .data import calls, draw, mix, words
from .features import DIM, MIC_DIM, extract
from .model import Detector
from .policy import DEADLINE, calibrate, evidence, minutes, stops

METHODS = ("residual", "mic", "duplex")
DB = (-10, -5, 0, 5, 10)


def load_net(run, name):
    net = Detector(MIC_DIM if name == "mic" else DIM)
    with np.load(run / f"{name}.npz", allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return net.eval()


class Scorer:
    def __init__(self, run):
        self.mic = load_net(run, "mic")
        self.duplex = load_net(run, "duplex")

    @torch.inference_mode()
    def __call__(self, audio):
        x = torch.from_numpy(extract(audio))[None]
        return {
            "residual": evidence(x[0, :, -1].numpy()),
            "mic": evidence(self.mic(x[:, :, :MIC_DIM])[0].sigmoid().numpy()),
            "duplex": evidence(self.duplex(x)[0].sigmoid().numpy()),
        }


def paired_trials(root, echoes, scorer, repeats):
    words_by_split = list(words(root, "test"))
    rng = np.random.default_rng(92)
    for call in echoes:
        for _ in range(repeats):
            word = words_by_split[rng.integers(len(words_by_split))]
            audio, start, near = draw(call, word, rng)
            for db in DB:
                mixture = mix(audio, near, start, db)
                yield call.session, call.moving, db, start // HOP, scorer(mixture)


def alert_rate(traces, threshold):
    n = sum(sum(1 for _ in stops(x, threshold)) for x in traces)
    return dict(
        stops=n, minutes=round(minutes(traces), 3), per_minute=round(n / minutes(traces), 3)
    )


def session_test(negative, positive, threshold):
    # Equal playback duration for both classes. No onset annotations are assumed.
    a, b = [np.array([np.max(s[:900]) for s in traces]) for traces in (negative, positive)]
    auc = np.mean((b[:, None] > a) + 0.5 * (b[:, None] == a))
    return dict(
        auc=round(float(auc), 4),
        echo_flagged=int(sum(a >= threshold)),
        overlap_flagged=int(sum(b >= threshold)),
        per_class=len(a),
    )


def deadline_summary(delays):
    hits = delays[(delays > 0) & (delays <= DEADLINE)]
    return dict(
        n=len(delays),
        detected=len(hits),
        early=int(sum(delays <= 0)),
        recall=round(len(hits) / len(delays), 4),
        median_ms=float(np.median(hits) * 10) if len(hits) else None,
    )


def analyse(rows, method, cutoff):
    # One false stop before the local voice invalidates the entire trial.
    latency = np.array([next(stops(s[method], cutoff), 10000) - t for _, _, _, t, s in rows])
    db = np.array([v[2] for v in rows])
    moving = np.array([v[1] for v in rows])
    return dict(
        overall=deadline_summary(latency),
        by_db={str(k): deadline_summary(latency[db == k]) for k in DB},
        moving=deadline_summary(latency[moving]),
        stationary=deadline_summary(latency[~moving]),
    ), (latency > 0) & (latency <= DEADLINE)


def bootstrap(rows, scores):
    """Resample whole recording IDs so levels and movement stay together."""
    groups = np.array([r[0] for r in rows])
    delta = scores["duplex"].astype(float) - scores["mic"]
    gain = np.array([delta[groups == key].mean() for key in np.unique(groups)])
    draws = np.random.default_rng(44).choice(gain, (5000, len(gain))).mean(axis=1)
    return dict(
        duplex_minus_mic=round(float(gain.mean()), 4),
        ci95=np.quantile(draws, [0.025, 0.975]).round(4).tolist(),
    )


def run_benchmark(root, run, repeats, budget):
    scorer = Scorer(run)
    calibration = [scorer(x.audio) for x in calls(root, "calibration")]
    thresholds = {k: calibrate([s[k] for s in calibration], budget) for k in METHODS}
    print("Frozen operating points", thresholds, flush=True)
    echoes = list(calls(root, "test"))
    dry = [scorer(c.audio) for c in echoes]
    real = [scorer(c.audio) for c in calls(root, "test", "doubletalk")]
    rows = list(paired_trials(root, echoes, scorer, repeats))
    report = dict(thresholds=thresholds, calibration_budget=budget, repeats=repeats)
    hits = {}
    for method, cut in thresholds.items():
        negative = [s[method] for s in dry]
        summary, hits[method] = analyse(rows, method, cut)
        report[method] = dict(
            calibration=alert_rate([s[method] for s in calibration], cut),
            echo_only=alert_rate(negative, cut),
            original_recordings=session_test(negative, [s[method] for s in real], cut),
            inserted=summary,
        )
    # Freeze all candidate operating points on echo-only calibration calls.
    # This sweep illustrates trade-offs and never selects a model on the test set.
    report["sweep"] = {}
    for method in METHODS:
        points = []
        for target in [0.25, 0.5, 1, 2, 4, 8]:
            cutoff = calibrate([s[method] for s in calibration], target)
            false = alert_rate([s[method] for s in dry], cutoff)
            timed, _ = analyse(rows, method, cutoff)
            points.append(
                dict(
                    budget=target,
                    cutoff=cutoff,
                    false_per_min=false["per_minute"],
                    recall=timed["overall"]["recall"],
                )
            )
        report["sweep"][method] = points
    report["paired"] = bootstrap(rows, hits)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--budget", type=float, default=2.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run_benchmark(args.data, args.run, args.repeats, args.budget)
    (args.run / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in METHODS:
        print(
            k,
            report[k]["inserted"]["overall"],
            report[k]["echo_only"],
            report[k]["original_recordings"],
        )


if __name__ == "__main__":
    main()
