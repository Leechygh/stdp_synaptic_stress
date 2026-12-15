#!/usr/bin/env python3
"""Print and save the first and last five cycle means for a 30-cycle stress run."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean


FIRST_CYCLES = range(1, 6)
LAST_CYCLES = range(26, 31)
METRICS = (
    ("accuracy", "Mean accuracy", "%"),
    ("mean_test_spikes", "Mean number of spikes per test sample", ""),
    ("mean_test_active_neurons", "Mean number of active neurons per test sample", ""),
)


def summarize(summary_path):
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("Expected summary.json to contain a list of cycle records")

    by_cycle = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("epoch")) is not int:
            raise ValueError("Each summary record must have an integer epoch")
        cycle = row["epoch"]
        if cycle in by_cycle:
            raise ValueError(f"Duplicate cycle {cycle} in {summary_path}")
        by_cycle[cycle] = row

    missing = [str(cycle) for cycle in (*FIRST_CYCLES, *LAST_CYCLES)
               if cycle not in by_cycle]
    if missing:
        raise ValueError(f"Missing required cycles: {', '.join(missing)}")

    lines = []
    for key, label, unit in METRICS:
        for window, cycles in (("first 5", FIRST_CYCLES), ("last 5", LAST_CYCLES)):
            values = []
            for cycle in cycles:
                value = by_cycle[cycle].get(key)
                if (type(value) not in (int, float) or not isfinite(value)
                        or value < 0 or (key == "accuracy" and value > 1)):
                    raise ValueError(f"Cycle {cycle} has missing or invalid {key}: {value!r}")
                values.append(value)
            average = mean(values) * (100 if key == "accuracy" else 1)
            lines.append(f"{label}, {window} cycles ({cycles[0]}–{cycles[-1]}): {average:.2f}{unit}")

    last_cycle = by_cycle[30]
    failed = last_cycle.get("cumulative_failed_synapses")
    if type(failed) is not int or failed < 0:
        raise ValueError(f"Cycle 30 has missing or invalid cumulative_failed_synapses: {failed!r}")
    total = last_cycle.get("n_physical_plastic_synapses")
    if total is None:
        fraction = last_cycle.get("failed_fraction")
        if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
            raise ValueError("Cycle 30 needs n_physical_plastic_synapses or a valid failed_fraction")
    else:
        if type(total) is not int or not 0 < total or failed > total:
            raise ValueError(f"Cycle 30 has invalid n_physical_plastic_synapses: {total!r}")
        fraction = failed / total
    lines.append(f"Total failed synapses after 30 cycles: {failed:,} ({fraction:.2%})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory or path to its summary.json")
    parser.add_argument("--output", type=Path, help="Text report path (default: run_summary.txt beside summary.json)")
    args = parser.parse_args()

    run = args.run.expanduser()
    summary_path = run / "summary.json" if run.is_dir() else run
    output_path = args.output.expanduser() if args.output else summary_path.with_name("run_summary.txt")
    try:
        if output_path.resolve() == summary_path.resolve() or (
            output_path.exists() and summary_path.exists() and output_path.samefile(summary_path)
        ):
            raise ValueError("The output path must differ from the input summary")
        report = summarize(summary_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report, end="")
    print(f"Saved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
