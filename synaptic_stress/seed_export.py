"""Export the records needed to include one finished SSALRS seed in a report."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .results import SAMPLE_FILES
from .seed_report import CYCLES, DEFAULT_ROOT, load_seed


def export_seed(seed, root, output):
    directory = root / f"seed_{seed}"
    runs = load_seed(seed, directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("xb")
    try:
        with stream, ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for run in runs.values():
                for name in ("config.json", "summary.json"):
                    path = run.path / name
                    archive.write(path, path.relative_to(root))
                for cycle in CYCLES:
                    stage = run.path / f"{cycle:02d}_mnist"
                    for name in SAMPLE_FILES:
                        path = stage / name
                        archive.write(path, path.relative_to(root))
    except (OSError, KeyboardInterrupt):
        output.unlink()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Directory holding seed_N folders")
    parser.add_argument("--output", type=Path, help="Output ZIP (default: ssalrs-seed-N.zip)")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    output = args.output or Path(f"ssalrs-seed-{args.seed}.zip")
    try:
        export_seed(args.seed, args.root, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Exported seed {args.seed} to {output}")


if __name__ == "__main__":
    main()
