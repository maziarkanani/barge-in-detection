"""Generate the README figure from the reported event counts and calibration sweep."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
SERIES = [
    ("duplex", "Mic + playback", "#006e86", "o"),
    ("mic", "Mic only", "#c64c28", "s"),
    ("residual", "Spectral residual", "#65728c", "^"),
]


def main():
    report = json.loads((ROOT / "scores.json").read_text())
    fig, (volume, tradeoff) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.974, bottom=0.20, top=0.75, wspace=0.115)
    for ax, title in (
        (volume, "How loud is the interruption?"),
        (tradeoff, "How often does playback stop by mistake?"),
    ):
        ax.set_title(
            title, fontsize=12.5, loc="left", fontweight="semibold", pad=15, color="#162c41"
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#3f5064", labelsize=11)
        ax.grid(axis="y", color="#dee6ec")
        ax.set_ylim(-0.012, 0.81)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    volume.set_ylabel("Detected within 250 ms", fontsize=11, labelpad=10, color="#324358")
    volume.set_xticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
    volume.set_xlabel(
        "Local voice relative to echo and noise (dB)", fontsize=11, labelpad=12, color="#324358"
    )
    tradeoff.set_xlabel(
        "False stops per minute of echo-only audio", fontsize=11, labelpad=12, color="#324358"
    )
    tradeoff.set_xscale("log")
    tradeoff.set_xticks(
        [0.125, 0.25, 0.5, 1, 2, 4, 8, 16], ["⅛", "¼", "½", "1", "2", "4", "8", "16"]
    )
    tradeoff.set_xlim(0.115, 16.75)
    tradeoff.minorticks_off()
    for key, label, col, marker in SERIES:
        by_level = report[key]["inserted"]["by_db"]
        xs = sorted(map(int, by_level))
        line = dict(
            marker=marker, color=col, label=label, lw=2.1, ms=7.5, mec="white", mew=1, zorder=3
        )
        volume.plot(xs, [by_level[str(x)]["recall"] for x in xs], **line)
        points = report["sweep"][key]
        tradeoff.plot([p["false_per_min"] for p in points], [p["recall"] for p in points], **line)
        default = report[key]
        tradeoff.scatter(
            default["echo_only"]["per_minute"],
            default["inserted"]["overall"]["recall"],
            s=170,
            edgecolors=col,
            lw=1.5,
            facecolors="none",
            zorder=4,
        )
    fig.legend(
        *volume.get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        fontsize=12,
        frameon=False,
        labelcolor="#273749",
        bbox_to_anchor=(0.50, 0.99),
    )
    fig.savefig(ROOT / "operating-points.png", dpi=140, facecolor="white")


if __name__ == "__main__":
    main()
