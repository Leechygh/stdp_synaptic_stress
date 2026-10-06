#!/usr/bin/env python3
"""Plot final cumulative significant-update counts for two or three remapping runs."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = ("no_remap", "random", "spread_stress")
COLORS = {"no_remap": "#4477AA", "random": "#EE7733", "spread_stress": "#228833"}


def final_counts(root: Path, method: str, epoch: int | None = None, run: int | None = None) -> tuple[Path, np.ndarray]:
    directory = root / method
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing method directory: {directory}")
    candidates = [
        p for p in directory.rglob("*.npy")
        if "significant" in p.name.lower()
        and "update" in p.name.lower()
        and ("count" in p.name.lower() or "cumul" in p.name.lower())
        and not any(word in p.name.lower() for word in ("increment", "delta", "per_epoch"))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No cumulative significant-update counts .npy found under {directory}"
        )

    def checkpoint(path: Path) -> tuple[int | None, int | None]:
        relative = path.relative_to(directory).as_posix().lower()
        runs = re.findall(r"(?:run|stage|step|round|cycle)[_-]?(\d+)", relative)
        # Campaigns store global epochs as 01_mnist, 02_kmnist, etc.
        first_folder = path.relative_to(directory).parts[0]
        campaign = re.match(r"^(\d+)_", first_folder) if path.parent != directory else None
        epochs = re.findall(r"epoch[_-]?(\d+)", relative)
        suffix = re.findall(r"(\d+)(?=\.npy$)", path.name.lower())
        return (int(runs[-1]) if runs else None,
                int(campaign.group(1)) if campaign else
                (int(epochs[-1]) if epochs else (int(suffix[-1]) if suffix else None)))

    if run is not None:
        candidates = [p for p in candidates if checkpoint(p)[0] == run]
    if epoch is not None:
        candidates = [p for p in candidates if checkpoint(p)[1] == epoch]
    if not candidates:
        raise FileNotFoundError(
            f"No cumulative counts matching epoch={epoch}, run={run} under {directory}. "
            "Use the numbers in your saved checkpoint paths."
        )
    if epoch is not None and run is None:
        runs = {checkpoint(p)[0] for p in candidates}
        if len(runs) > 1:
            raise ValueError(
                f"Epoch {epoch} occurs in multiple runs under {directory}: "
                f"{sorted(str(r) for r in runs)}. Specify --run as well."
            )

    def order(path: Path) -> tuple[int, int, int, int, str]:
        run_number, epoch_number = checkpoint(path)
        relative = path.relative_to(directory).as_posix().lower()
        return (run_number if run_number is not None else -1,
                epoch_number if epoch_number is not None else -1,
                int("cumul" in path.name.lower()),
                int(re.findall(r"sample[_-]?(\d+)", relative)[-1])
                if re.findall(r"sample[_-]?(\d+)", relative) else -1,
                relative)

    selected = max(candidates, key=order)
    counts = np.asarray(np.load(selected, allow_pickle=False), dtype=np.float64).ravel()
    if counts.size == 0 or not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError(f"Invalid counts in {selected}")
    print(f"{method}: {selected} | {counts.size} synapses | mean={counts.mean():.2f} | max={counts.max():.0f}")
    return selected, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/local_sequence"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=None,
                        help="Two or three methods to compare; default: detect available directories")
    parser.add_argument("--epoch", type=int, default=None,
                        help="Global campaign folder number (e.g. 06_emnist_letters), or saved epoch number; default: latest checkpoint")
    parser.add_argument("--run", type=int, default=None,
                        help="Saved run/round/cycle number, if epoch numbering restarts in each run")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--log-y", action="store_true", help="Use a log scale for rare large counts")
    args = parser.parse_args()
    if args.bins < 1:
        parser.error("--bins must be positive")
    if args.epoch is not None and args.epoch < 0:
        parser.error("--epoch must be nonnegative")
    if args.run is not None and args.run < 0:
        parser.error("--run must be nonnegative")
    methods = args.methods
    if methods is None:
        methods = [name for name in METHODS if (args.root / name).is_dir()]
    if len(methods) not in (2, 3) or len(set(methods)) != len(methods):
        parser.error("Select two or three distinct methods with --methods, or provide their directories under --root")
    samples = []
    for name in methods:
        counts = final_counts(args.root, name, epoch=args.epoch, run=args.run)[1]
        # The campaign's right-hand panel plots updated physical synapses.
        # Zero entries in the saved dense arrays (including absent connections)
        # are not included in that panel.
        active = counts[counts > 0]
        if active.size == 0:
            raise ValueError(f"No positive significant-update counts for {name}")
        print(f"{name}: plotting {active.size:,} positive-count synapses")
        samples.append(active)
    upper = max(float(x.max()) for x in samples)
    edges = np.linspace(0, upper, args.bins + 1)
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 3.3 * len(methods)), sharex=True, sharey=True,
                             layout="constrained")
    for ax, name, values in zip(axes, methods, samples):
        ax.hist(values, bins=edges, color=COLORS[name], edgecolor="white", linewidth=0.4)
        label = name
        if args.run is not None:
            label += f" — run {args.run}"
        if args.epoch is not None:
            label += f" — epoch {args.epoch}"
        ax.set_title(label)
        ax.set_ylabel("Number of synapses")
        if args.log_y:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Cumulative significant updates per physical synapse")
    suffix = ""
    if args.run is not None:
        suffix += f"_run_{args.run}"
    if args.epoch is not None:
        suffix += f"_epoch_{args.epoch}"
    output = args.output or args.root / f"final_significant_update_histograms_stacked{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    print(f"Saved: {output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
