"""Plot cumulative synaptic stress by input pixel after the third dataset.

Run from the repository root with ``python3 -m tests.plot_input_stress_heatmap``.
The color at each input pixel is the mean cumulative count over its connected
synapses. This avoids assigning extra weight to pixels with more connections.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("no_remap", "random", "spread_stress"),
                        default="no_remap")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Override the default third-stage directory")
    args = parser.parse_args()
    run_dir = args.run_dir or Path("results/local_sequence") / args.method / "03_emnist_letters"

    with (run_dir / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    side = int(config["crop_size"])
    counts = np.load(run_dir / "cumulative_significant_updates.npy", allow_pickle=False)
    mask = np.load(run_dir / "connection_mask.npy", allow_pickle=False)
    if counts.shape != mask.shape or counts.ndim != 2 or counts.shape[1] != side * side:
        raise ValueError(f"Incompatible counts {counts.shape}, mask {mask.shape}, input side {side}")
    mask = mask.astype(bool)
    if np.any(counts < 0) or np.any(counts[~mask]):
        raise ValueError("Counts must be nonnegative and zero outside physical synapses")

    fanout = mask.sum(axis=0)
    stress = np.divide(
        counts.astype(np.float64).sum(axis=0),
        fanout,
        out=np.zeros(side * side, dtype=np.float64),
        where=fanout > 0,
    ).reshape(side, side)
    np.save(run_dir / "cumulative_input_stress_mean.npy", stress)

    fig, ax = plt.subplots(figsize=(6.2, 5.4), constrained_layout=True)
    im = ax.imshow(stress, cmap="magma", origin="upper", interpolation="nearest", vmin=0)
    ax.set(title=f"Cumulative input stress after {config['dataset']}",
           xlabel="Input column", ylabel="Input row")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.035)
    colorbar.set_label("Mean significant updates per connected synapse")
    for extension in ("png", "pdf"):
        fig.savefig(run_dir / f"cumulative_input_stress_heatmap.{extension}", dpi=300)
    plt.close(fig)
    print(f"Saved heatmap and {side}×{side} values in {run_dir.resolve()}")


if __name__ == "__main__":
    main()
