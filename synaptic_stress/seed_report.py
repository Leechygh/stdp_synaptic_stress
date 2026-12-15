"""Summarize matched SSALRS repeats across redistribution strategies."""
import argparse
from pathlib import Path

import numpy as np

from .figure_style import STRATEGY_LABEL, STYLE, plt, save_png, style_axis
from .results import METRICS, check_samples, check_settings, load_campaign, scientific_fields, write_csv
from .summarize import FIRST_CYCLES, LAST_CYCLES

DEFAULT_ROOT = Path("results/ssalrs-seeds")
CYCLES = range(1, 31)
METHODS = tuple(STYLE)
EXPECTED_CONFIG = {
    "architecture": "local", "dataset": "mnist", "failure_mode": "lrs",
    "classes_per_cycle": 5, "class_policy": "per-cycle", "train_limit": 10000,
    "assign_limit": 5000, "test_limit": 4000, "crop_size": 20,
    "kernel_size": 12, "stride": 4, "n_filters": 100,
    "significant_update_threshold": 0.005, "failure_after_updates": 500,
}


def find_seed_dirs(roots, selected=None):
    """Discover unique seed directories across one or more result roots."""
    selected = None if selected is None else set(selected)
    found = {}
    for root in roots:
        for directory in sorted(root.iterdir()):
            prefix, _, suffix = directory.name.partition("_")
            if prefix != "seed" or not suffix.isascii() or not suffix.isdecimal():
                continue
            seed = int(suffix)
            if directory.name != f"seed_{seed}" or not directory.is_dir():
                continue
            if selected is not None and seed not in selected:
                continue
            path = directory.resolve()
            if seed in found and found[seed] != path:
                raise ValueError(f"Seed {seed} appears in both {found[seed]} and {path}")
            found[seed] = path

    if selected is not None and (missing := selected - found.keys()):
        raise ValueError(f"Missing seed directories for {sorted(missing)}")
    if len(found) < 2:
        raise ValueError("Provide at least two distinct seeds to compute a sample standard deviation")
    return dict(sorted(found.items()))


def load_seed(seed, directory):
    runs = {}
    fields = scientific_fields("local")
    for method in METHODS:
        path = directory / "lrs" / method
        run = load_campaign(path, CYCLES[-1], complete=True)
        expected = {**EXPECTED_CONFIG, "seed": seed, "remap_method": method}
        mismatch = [key for key, value in expected.items() if run.config.get(key) != value]
        if mismatch:
            raise ValueError(f"{path}: unexpected settings: {', '.join(mismatch)}")
        for cycle, row in run.rows.items():
            if row.get("n_physical_plastic_synapses") != 129600 or row.get("n_output_neurons") != 900:
                raise ValueError(f"{path}: unexpected topology in cycle {cycle}")
            if type(row.get("cumulative_failed_synapses")) is not int:
                raise ValueError(f"{path}: missing cumulative failure count in cycle {cycle}")
        baseline = runs.get("no_remap", run)
        check_settings(baseline, run, fields, strict=True)
        if method != "no_remap":
            check_samples(baseline, run, CYCLES, strict=True)
        runs[method] = run
    return runs


def load_repeats(directories):
    runs = {}
    anchor = None
    fields = tuple(key for key in scientific_fields("local") if key != "seed")
    for seed, directory in directories.items():
        repeats = load_seed(seed, directory)
        baseline = repeats["no_remap"]
        if anchor is None:
            anchor = baseline
        else:
            check_settings(anchor, baseline, fields, strict=True)
        runs.update({(seed, method): run for method, run in repeats.items()})
    return runs


def mean_and_sd(samples):
    return samples.mean(axis=0), samples.std(axis=0, ddof=1)


def report(runs, out):
    seeds = sorted({seed for seed, _ in runs})
    out.mkdir(parents=True, exist_ok=True)
    by_cycle, paired, per_seed = [], [], []
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 7.1), sharex=True, layout="constrained")
    delta_fig, delta_ax = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    raw_deltas = []
    baseline = np.array([runs[seed, "no_remap"].series("accuracy", CYCLES, 100) for seed in seeds])
    for method, (color, line, marker) in STYLE.items():
        repeats = [runs[seed, method] for seed in seeds]
        for ax, (key, scale, ylabel) in zip(axes, METRICS):
            samples = np.array([run.series(key, CYCLES, scale) for run in repeats])
            avg, sd = mean_and_sd(samples)
            ax.fill_between(CYCLES, avg - sd, avg + sd, color=color, alpha=0.16, linewidth=0)
            ax.plot(CYCLES, avg, color=color, linestyle=line, marker=marker, markersize=3,
                    label=STRATEGY_LABEL[method])
            ax.set_ylabel(ylabel)
            style_axis(ax, CYCLES[-1])
            unit = "percent" if scale == 100 else "updates_per_synapse"
            by_cycle.extend(dict(epoch=cycle, remap_method=method, metric=key, unit=unit,
                                 n_seeds=len(seeds), mean=a, sample_sd=s)
                            for cycle, a, s in zip(CYCLES, avg, sd))

        accuracy = np.array([run.series("accuracy", CYCLES, 100) for run in repeats])
        difference = accuracy - baseline
        if method != "no_remap":
            avg, sd = mean_and_sd(difference)
            delta_ax.fill_between(CYCLES, avg - sd, avg + sd, color=color, alpha=0.16, linewidth=0)
            delta_ax.plot(CYCLES, avg, color=color, linestyle=line, marker=marker, markersize=3,
                          label=STRATEGY_LABEL[method])
            paired.extend(dict(epoch=cycle, comparison_method=method, n_seeds=len(seeds),
                               mean_difference_pp=a, sample_sd_pp=s)
                          for cycle, a, s in zip(CYCLES, avg, sd))
            raw_deltas.extend(dict(seed=seed, epoch=cycle, comparison_method=method, difference_pp=value)
                              for seed, values in zip(seeds, difference)
                              for cycle, value in zip(CYCLES, values))

        for seed, run, delta in zip(seeds, repeats, difference):
            first_failure = next((cycle for cycle in CYCLES
                                  if run.rows[cycle]["cumulative_failed_synapses"] > 0), None)
            per_seed.append(dict(
                seed=seed, remap_method=method, first_failure_cycle=first_failure,
                first_5_accuracy_percent=run.series("accuracy", FIRST_CYCLES, 100).mean(),
                last_5_accuracy_percent=run.series("accuracy", LAST_CYCLES, 100).mean(),
                first_5_difference_pp=delta[:5].mean(), last_5_difference_pp=delta[-5:].mean(),
                failed_synapses_cycle_30=run.rows[30]["cumulative_failed_synapses"],
                failed_percent_cycle_30=100 * run.rows[30]["failed_fraction"],
            ))

    axes[0].set_title(f"Local SSALRS across {len(seeds)} seeds")
    axes[-1].set_xlabel("Training cycle")
    axes[-1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    save_png(fig, out / "ssalrs_seed_overview.png")
    style_axis(delta_ax, CYCLES[-1])
    delta_ax.axhline(0, color="0.35", lw=0.9)
    delta_ax.set(xlabel="Training cycle", ylabel="Accuracy difference (pp)",
                 title="Paired differences from no redistribution")
    delta_ax.legend(frameon=False, fontsize=8)
    save_png(delta_fig, out / "ssalrs_seed_accuracy_difference.png")
    write_csv(out / "seed_cycle_statistics.csv", by_cycle)
    write_csv(out / "seed_paired_statistics.csv", paired)
    write_csv(out / "seed_paired_differences.csv", raw_deltas)
    write_csv(out / "seed_campaign_statistics.csv", per_seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append",
                        help="Directory holding seed_N folders. Repeat to combine multiple roots.")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Select seed IDs. By default use every discovered seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/ssalrs-seeds"))
    args = parser.parse_args(argv)
    try:
        directories = find_seed_dirs(args.root or [DEFAULT_ROOT], args.seeds)
        report(load_repeats(directories), args.output_dir)
        print(f"Reported seeds {', '.join(map(str, directories))} in {args.output_dir}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
