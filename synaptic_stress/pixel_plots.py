#!/usr/bin/env python3
"""Plot pixel activity and synaptic stress from the correlation CSVs.

Repeat --run LABEL PATH for each run. PATH can be a run directory or its
pixel_stress_analysis directory. Requires Matplotlib and NumPy.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np

from .figure_style import save_png


ACTIVITY = "expected_input_spikes_per_image"
STRESS_COLUMNS = {
    "mean": ("mean_updates_per_routed_synapse", "Mean updates per routed synapse", ""),
    "total": ("significant_updates", "Total updates per pixel", "_total_updates"),
}
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#555555")
LINE_STYLES = ("-", "--", "-.", ":", "-")


@dataclass
class Run:
    label: str
    pixel_path: Path
    correlations: dict


def csv_rows(path, required):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        yield from reader


def load_run(label, path, metrics):
    if (path / "pixel_stress_analysis").is_dir():
        path = path / "pixel_stress_analysis"
    correlation_path = path / "epoch_correlations.csv"
    correlations = {}
    for row in csv_rows(correlation_path, ("epoch", *metrics)):
        cycle = int(row["epoch"])
        if cycle in correlations:
            raise ValueError(f"{correlation_path}: duplicate cycle {cycle}")
        correlations[cycle] = tuple(float(row[key]) for key in metrics)
    if not correlations:
        raise ValueError(f"{correlation_path}: no correlation rows")
    return Run(label, path / "epoch_pixel_distributions.csv", correlations)


def load_pixel_maps(run, cycles, stress_column):
    pixels = {cycle: {} for cycle in cycles}
    required = ("epoch", "row", "col", ACTIVITY, "routed_synapses", stress_column)
    for row in csv_rows(run.pixel_path, required):
        cycle = int(row["epoch"])
        if cycle not in pixels:
            continue
        coord = int(row["row"]), int(row["col"])
        if min(coord) < 0 or coord in pixels[cycle]:
            raise ValueError(f"{run.pixel_path}: invalid or duplicate coordinate {coord} in cycle {cycle}")
        stress = float(row[stress_column]) if int(row["routed_synapses"]) > 0 else np.nan
        pixels[cycle][coord] = float(row[ACTIVITY]), stress

    maps = {}
    for cycle, values in pixels.items():
        if not values:
            raise ValueError(f"{run.pixel_path}: no pixels for cycle {cycle}")
        height = max(y for y, _ in values) + 1
        width = max(x for _, x in values) + 1
        if len(values) != height * width:
            raise ValueError(f"{run.pixel_path}: incomplete pixel grid in cycle {cycle}")
        grid = np.empty((height, width, 2), dtype=float)
        for (y, x), pair in values.items():
            grid[y, x] = pair
        maps[cycle] = grid[..., 0], grid[..., 1]
    return maps


def plot_correlations(runs, out, statistics, mode):
    fig, axes = plt.subplots(1, len(statistics), figsize=(4.5 * len(statistics), 3.5),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    axes = axes[0]
    cycles = range(min(min(run.correlations) for run in runs),
                   max(max(run.correlations) for run in runs) + 1)
    for index, (ax, title) in enumerate(zip(axes, statistics)):
        for i, run in enumerate(runs):
            values = [run.correlations[cycle][index] if cycle in run.correlations else np.nan
                      for cycle in cycles]
            ax.plot(cycles, values, color=PALETTE[i % len(PALETTE)],
                    linestyle=LINE_STYLES[i % len(LINE_STYLES)],
                    marker=("o", "s", "^", "D", "P")[i % len(PALETTE)],
                    markersize=3, linewidth=1.5, label=run.label)
        ax.set(title=title if len(statistics) > 1 else "", xlabel="Training cycle", ylim=(-1.04, 1.04))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0, color="0.5", linewidth=0.8, zorder=0)
    axes[0].set_ylabel(statistics[0] if len(statistics) == 1 else "Correlation coefficient")
    axes[-1].legend(frameon=False, fontsize=9)
    stem = "spearman" if len(statistics) == 1 else "correlations"
    save_png(fig, out / f"{stem}_over_cycles_{mode}.png")


def map_upper_bound(arrays, index):
    maximum = max((np.max(grid[index][np.isfinite(grid[index])], initial=0)
                   for maps in arrays for grid in maps.values()), default=0)
    return maximum if maximum > 0 else 1.0


def plot_pixels(runs, maps, cycles, out, statistics, mode, stress_label):
    activity_max = map_upper_bound(maps, 0)
    stress_max = map_upper_bound(maps, 1)
    for cycle in cycles:
        fig, axes = plt.subplots(3, len(runs), squeeze=False,
                                 figsize=(3.0 * len(runs) + 1.6, 8.0), layout="constrained")
        fig.suptitle(f"Training cycle {cycle}", fontsize=14)
        for i, (run, run_maps) in enumerate(zip(runs, maps)):
            activity, stress = run_maps[cycle]
            activity_image = axes[0, i].imshow(activity, cmap="viridis", vmin=0,
                                                vmax=activity_max, interpolation="nearest")
            stress_image = axes[1, i].imshow(stress, cmap="magma", vmin=0,
                                              vmax=stress_max, interpolation="nearest")
            axes[1, i].set_facecolor("#dedede")
            axes[0, i].set_title(run.label, fontsize=11)
            for ax in axes[:2, i]:
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)

            ax = axes[2, i]
            valid = np.isfinite(activity) & np.isfinite(stress)
            ax.scatter(activity[valid], stress[valid], s=10, alpha=0.55,
                       color=PALETTE[i % len(PALETTE)], edgecolors="none", rasterized=True)
            coefficients = [f"{value:.2f}" if np.isfinite(value) else "undefined"
                            for value in run.correlations[cycle]]
            annotation = "   ".join(f"{name} = {value}" for name, value in zip(statistics, coefficients))
            ax.set(title=annotation,
                   xlim=(-0.03 * activity_max, 1.04 * activity_max),
                   ylim=(-0.03 * stress_max, 1.04 * stress_max),
                   xlabel="Expected input spikes per image")
            ax.title.set_fontsize(9)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)

        axes[2, 0].set_ylabel(stress_label)
        fig.colorbar(activity_image, ax=axes[0, :].tolist(), shrink=0.80,
                     label="Expected input spikes per image")
        fig.colorbar(stress_image, ax=axes[1, :].tolist(), shrink=0.80, label=stress_label)
        save_png(fig, out / f"cycle_{cycle:02d}_pixel_activity_stress_{mode}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs=2, metavar=("LABEL", "PATH"), action="append", required=True,
                        help="Run label and path. Repeat to compare multiple runs.")
    parser.add_argument("--cycles", nargs="+", metavar="N",
                        help="Cycles for the maps and scatter plots (default: first and last shared cycle). Use 'all' for every shared cycle.")
    parser.add_argument("--stress", choices=STRESS_COLUMNS, default="mean",
                        help="Stress measure for all plots (default: mean updates per routed synapse).")
    parser.add_argument("--correlations", choices=("spearman", "both"), default="spearman")
    parser.add_argument("--out", type=Path, default=Path("results/figures/pixel-activity"),
                        help="Directory for the figures.")
    args = parser.parse_args()
    column, stress_label, suffix = STRESS_COLUMNS[args.stress]
    metrics = ("spearman_rho" + suffix,)
    statistics = (r"Spearman $\rho$",)
    if args.correlations == "both":
        metrics = ("pearson_r" + suffix, *metrics)
        statistics = ("Pearson $r$", *statistics)

    try:
        runs = [load_run(label, Path(path).expanduser(), metrics) for label, path in args.run]
        shared = sorted(set.intersection(*(set(run.correlations) for run in runs)))
        if not shared:
            raise ValueError("The runs have no training cycles in common")
        if args.cycles == ["all"]:
            cycles = shared
        elif args.cycles:
            cycles = sorted({int(cycle) for cycle in args.cycles})
            missing = sorted(set(cycles) - set(shared))
            if missing:
                raise ValueError(f"Cycles absent from one or more correlation CSVs: {missing}")
        else:
            cycles = sorted({shared[0], shared[-1]})
        maps = [load_pixel_maps(run, cycles, column) for run in runs]
        args.out.mkdir(parents=True, exist_ok=True)
        plot_correlations(runs, args.out, statistics, args.stress)
        plot_pixels(runs, maps, cycles, args.out, statistics, args.stress, stress_label)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Plotted {len(runs)} runs and pixel maps for {len(cycles)} cycles in {args.out}")


if __name__ == "__main__":
    main()
