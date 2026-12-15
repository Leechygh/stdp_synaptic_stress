"""Generate PNG figures and CSV tables for the architecture and redistribution studies."""
import argparse
from pathlib import Path

import numpy as np

from .figure_style import FAULT_LABEL, STRATEGY_LABEL, STYLE, plt, save_png, style_axis
from .results import (
    METRICS, TASK_FIELDS, check_samples, check_settings, load_campaign, read_config,
    scientific_fields, write_csv,
)
from .summarize import FIRST_CYCLES, LAST_CYCLES, METRICS as WINDOW_METRICS


def discover(root, seed, architecture):
    runs = {}
    for summary in sorted(root.rglob("summary.json")):
        path = summary.parent
        if "interrupted_cycles" in path.relative_to(root).parts:
            continue
        config = read_config(path)
        key = config.get("failure_mode"), config.get("remap_method")
        if (config["architecture"] != architecture or config.get("seed") != seed
                or key[0] not in FAULT_LABEL or key[1] not in STYLE):
            continue
        if key in runs:
            raise ValueError(f"Multiple runs for {key} and seed {seed}: {runs[key]} and {path}. "
                             "Use repeated --run options to select campaign directories explicitly.")
        runs[key] = path
    return list(runs.values())


def redistribution(paths, architecture, seed, out, last, complete):
    runs = {}
    for path in paths:
        run = load_campaign(path, last, complete=complete)
        config = run.config
        mode, method = config.get("failure_mode"), config.get("remap_method")
        if config["architecture"] != architecture or config.get("seed") != seed:
            raise ValueError(f"{path}: expected architecture {architecture} and seed {seed}")
        if mode not in FAULT_LABEL or method not in STYLE or (mode, method) in runs:
            raise ValueError(f"{path}: unsupported or duplicate fault/strategy pair {(mode, method)}")
        runs[mode, method] = run
    if not runs:
        raise ValueError("No matching campaigns found")
    modes = [mode for mode in FAULT_LABEL if any(key[0] == mode for key in runs)]
    methods = [method for method in STYLE if any(key[1] == method for key in runs)]
    pairs = {}
    for (mode, method), run in runs.items():
        key = (mode, "no_remap")
        if key not in runs:
            raise ValueError(f"{mode}: a no-redistribution baseline is required")
        if method == "no_remap":
            continue
        base = runs[key]
        check_settings(base, run, scientific_fields(architecture))
        cycles = sorted(base.rows.keys() & run.rows.keys())
        if not cycles:
            raise ValueError(f"{mode}/{method}: no cycles overlap the baseline")
        check_samples(base, run, cycles)
        pairs[mode, method] = (cycles, 100 * (run.series("accuracy", cycles) - base.series("accuracy", cycles)))

    out.mkdir(parents=True, exist_ok=True)
    cycles = range(1, last + 1)
    for metrics, name in ((METRICS[:2], "overview"), (METRICS, "overview_with_stress")):
        fig, axes = plt.subplots(len(metrics), len(modes), figsize=(3.35 * len(modes), 2 * len(metrics) + 0.7),
                                 squeeze=False, sharex=True, sharey="row", layout="constrained")
        for col, mode in enumerate(modes):
            axes[0, col].set_title(FAULT_LABEL[mode], fontweight="bold")
            for row, (key, scale, label) in enumerate(metrics):
                ax = axes[row, col]
                for method in methods:
                    if (mode, method) not in runs:
                        continue
                    color, line, marker = STYLE[method]
                    ax.plot(cycles, runs[mode, method].series(key, cycles, scale), color=color,
                            linestyle=line, marker=marker, markersize=2.5, linewidth=1.35,
                            label=STRATEGY_LABEL[method])
                style_axis(ax, last)
                if col == 0:
                    ax.set_ylabel(label)
                if row < 2:
                    ax.set_ylim(0, 100)
            axes[-1, col].set_xlabel("Training cycle")
        handles = {}
        for ax in axes[0]:
            lines, labels = ax.get_legend_handles_labels()
            handles.update(zip(labels, lines))
        fig.legend(handles.values(), handles.keys(), loc="outside upper center",
                   ncols=3 if len(modes) > 1 else 1, frameon=False, fontsize=8)
        save_png(fig, out / f"{name}.png")

    write_csv(out / "all_metrics.csv", [
        {**row, "run": str(run.path), "failure_mode": mode, "remap_method": method, "seed": seed}
        for (mode, method), run in sorted(runs.items()) for row in run.rows.values()
    ])
    if pairs:
        plot_differences(out, last, modes, methods, pairs, runs)


def plot_differences(out, last, modes, methods, pairs, runs):
    compared = [method for method in methods if method != "no_remap"]
    fig, axes = plt.subplots(len(compared), len(modes), figsize=(3.35 * len(modes), 2.45 * len(compared)),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    limit = max(1., 1.08 * max(np.max(np.abs(values)) for _, values in pairs.values()))
    rows = []
    for row, method in enumerate(compared):
        for col, mode in enumerate(modes):
            ax = axes[row, col]
            ax.set_title(f"{FAULT_LABEL[mode]}\n{STRATEGY_LABEL[method]}", fontsize=9)
            style_axis(ax, last)
            ax.set_ylim(-limit, limit)
            ax.axhline(0, color="0.35", lw=0.8)
            if col == 0:
                ax.set_ylabel("Accuracy difference (pp)")
            if row == len(compared) - 1:
                ax.set_xlabel("Training cycle")
            if (mode, method) not in pairs:
                ax.text(.5, .5, "Campaign unavailable", ha="center", va="top", transform=ax.transAxes)
                continue
            cycles, differences = pairs[mode, method]
            colors = [STYLE["no_remap" if value < 0 else method][0] for value in differences]
            ax.bar(cycles, differences, color=colors, width=.75)
            for cycle, difference in zip(cycles, differences):
                baseline = runs[mode, "no_remap"].rows[cycle]["accuracy"] * 100
                accuracy = runs[mode, method].rows[cycle]["accuracy"] * 100
                rows.append(dict(failure_mode=mode, comparison_method=method,
                                 seed=runs[mode, method].config["seed"], epoch=cycle,
                                 no_remap_accuracy_percent=baseline, method_accuracy_percent=accuracy,
                                 method_minus_no_remap_pp=difference,
                                 winner="tie" if abs(difference) < 1e-9 else method if difference > 0 else "no_remap"))
    fig.suptitle("Accuracy relative to no redistribution")
    save_png(fig, out / "accuracy_difference.png")
    write_csv(out / "accuracy_difference.csv", rows)


def architecture_comparison(paths, out, last, complete):
    runs = [load_campaign(path, last, complete=complete) for path in paths]
    labels = ("Local (900)", "Fully connected (900)", "Fully connected (324)")
    expected = (("local", 900, 129600), ("diehl_cook", 900, 360000), ("diehl_cook", 324, 129600))
    for run, (architecture, neurons, synapses) in zip(runs, expected):
        if (run.config["architecture"] != architecture or run.config.get("failure_mode") != "lrs"
                or run.config.get("remap_method") != "no_remap"):
            raise ValueError(f"{run.path}: expected {architecture} / SSALRS / no redistribution")
        for cycle, row in run.rows.items():
            if (row.get("n_output_neurons") != neurons
                    or row.get("n_physical_plastic_synapses") != synapses):
                raise ValueError(f"{run.path}: unexpected topology in cycle {cycle}")
        if run is not runs[0]:
            check_settings(runs[0], run, TASK_FIELDS)
            check_samples(runs[0], run, sorted(runs[0].rows.keys() & run.rows.keys()))
    out.mkdir(parents=True, exist_ok=True)
    cycles = range(1, last + 1)
    metrics = (*METRICS[:2], ("mean_test_spikes", 1, "Spikes per test sample"),
               ("mean_test_active_neurons", 1, "Active neurons per test sample"))
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), sharex=True, layout="constrained")
    for ax, (key, scale, label) in zip(axes.flat, metrics):
        for run, name, (color, line, marker) in zip(runs, labels, STYLE.values()):
            ax.plot(cycles, run.series(key, cycles, scale), label=name, linestyle=line,
                    color=color, marker=marker, markersize=2.5)
        ax.set_ylabel(label)
        style_axis(ax, last)
        if scale == 100:
            ax.set_ylim(0, 100)
    for ax in axes[-1]:
        ax.set_xlabel("Training cycle")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    save_png(fig, out / "architecture_comparison.png")
    write_csv(out / "architecture_metrics.csv", [
        {**row, "architecture_label": label, "run": str(run.path)}
        for run, label in zip(runs, labels) for row in run.rows.values()
    ])
    windows = (("first_5", FIRST_CYCLES), ("last_5", LAST_CYCLES))
    if all(set(range(1, 31)) <= run.rows.keys() for run in runs):
        table = []
        for run, label in zip(runs, labels):
            row = {"architecture": label}
            for key, _, unit in WINDOW_METRICS:
                for window, subset in windows:
                    values = run.series(key, subset, 100 if unit == "%" else 1)
                    if not np.all(np.isfinite(values)) or np.any(values < 0):
                        raise ValueError(f"{run.path}: invalid {key} in {window}")
                    row[f"{key}_{'percent_' if unit == '%' else ''}{window}"] = values.mean()
            row["failed_synapses_cycle_30"] = run.rows[30]["cumulative_failed_synapses"]
            row["failed_percent_cycle_30"] = run.rows[30]["failed_fraction"] * 100
            table.append(row)
        write_csv(out / "architecture_summary.csv", table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Find one campaign per fault/strategy under this root")
    source.add_argument("--run", type=Path, action="append", help="Select specific redistribution campaigns")
    source.add_argument("--architecture-runs", type=Path, nargs=3, metavar=("LOCAL", "FC900", "FC324"),
                        help="Generate the SSALRS architecture comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--architecture", choices=("local", "diehl_cook"), default="local")
    parser.add_argument("--seed", type=int, default=0, help="Seed for redistribution figures")
    parser.add_argument("--through-cycle", "--through-epoch", type=int, default=30)
    parser.add_argument("--allow-partial", action="store_true", help="Allow incomplete cycle windows and leave gaps")
    args = parser.parse_args(argv)
    if args.through_cycle < 1:
        parser.error("--through-cycle must be positive")
    try:
        if args.architecture_runs:
            architecture_comparison(args.architecture_runs, args.output_dir, args.through_cycle, not args.allow_partial)
        else:
            paths = args.run or discover(args.root, args.seed, args.architecture)
            redistribution(paths, args.architecture, args.seed, args.output_dir,
                           args.through_cycle, not args.allow_partial)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
