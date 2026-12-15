"""Launch the MNIST endurance studies with explicit experiment parameters."""
import argparse
from pathlib import Path

from . import suite

STRATEGIES = ("no_remap", "spread_stress", "spread_until_failure")
FAULTS = ("lrs", "hrs", "mrs")

COMMON = (
    "--dataset", "mnist", "--classes-per-cycle", "5", "--class-policy", "per-cycle",
    "--epochs", "30", "--train-limit", "10000", "--assign-limit", "5000",
    "--test-limit", "4000", "--crop-size", "20", "--time-steps", "250",
    "--max-rate-hz", "60", "--w-min", "0.01", "--nu-pre", "0.012",
    "--nu-post", "0.003", "--tau-trace", "20", "--exc-threshold", "-52",
    "--inh-threshold", "-40", "--exc", "22.5", "--local-inhibition", "17.5",
    "--max-retries", "2", "--significant-update-threshold", "0.005",
    "--failure-after-updates", "500", "--no-stop-on-failure", "--num-workers", "0",
    "--stress-save-every", "0", "--max-plotted-neurons", "400",
)
LOCAL = (
    "--architecture", "local", "--kernel-size", "12", "--stride", "4", "--n-filters", "100",
    "--theta-plus", "0.05", "--tau", "100", "--tau-theta", "10000000", "--theta-scale", "0.5",
)
FC_900 = (
    "--architecture", "diehl_cook", "--n-hidden", "900",
    "--theta-plus", "0.1", "--tau", "20", "--tau-theta", "1000000", "--theta-scale", "0.75",
)
FC_324 = (
    "--architecture", "diehl_cook", "--n-hidden", "324",
    "--theta-plus", "0.035", "--tau", "20", "--tau-theta", "1000000", "--theta-scale", "0.5",
)
PRESETS = {
    "local": (LOCAL, ("0",), FAULTS, ("no_remap",)),
    "fc-900": (FC_900, ("0",), ("lrs",), ("no_remap",)),
    "fc-324": (FC_324, ("0",), ("lrs",), ("no_remap",)),
    "redistribution": (LOCAL, ("0",), FAULTS, STRATEGIES),
    "ssalrs-seeds": (LOCAL, tuple(map(str, range(5))), ("lrs",), STRATEGIES),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("study", choices=PRESETS)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=int, help="Run one explicit seed")
    selection.add_argument("--seeds", nargs="+", type=int, help="Run a list of explicit seeds")
    parser.add_argument("--modes", nargs="+", choices=FAULTS, help="Override the preset fault modes")
    parser.add_argument("--methods", nargs="+", choices=STRATEGIES, help="Override the preset strategies")
    parser.add_argument("--resume", action="store_true", help="Continue existing campaigns and skip completed ones")
    parser.add_argument("--dry-run", action="store_true", help="Print and validate commands without training")
    args = parser.parse_args(argv)
    topology, seeds, modes, methods = PRESETS[args.study]
    output = args.output_dir or Path("results") / args.study
    if args.seed is not None:
        seeds = (str(args.seed),)
    elif args.seeds is not None:
        seeds = tuple(map(str, args.seeds))
    options = [
        "--output-dir", str(output), "--seeds", *seeds,
        "--modes", *(args.modes or modes), "--methods", *(args.methods or methods),
    ]
    if args.resume:
        options.append("--resume")
    if args.dry_run:
        options.append("--dry-run")
    suite.main([
        *options, "--", *COMMON, *topology,
        "--data-dir", str(args.data_dir), "--threads", str(args.threads), "--device", args.device,
    ])
