"""Read and validate the campaign records used in the figures."""
import csv
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import warnings

import numpy as np


TASK_FIELDS = (
    "dataset", "seed", "classes_per_cycle", "class_policy", "train_limit",
    "assign_limit", "test_limit", "crop_size", "time_steps", "max_rate_hz", "max_retries",
    "failure_after_updates", "significant_update_threshold", "failure_mode",
)
MODEL_FIELDS = (
    "architecture", "w_min", "w_max", "nu_pre", "nu_post", "theta_scale",
    "theta_plus", "tau", "tau_theta", "tau_trace", "exc_threshold", "inh_threshold",
    "exc", "local_inhibition", "weight_sum_normalization", "full_snn_reset_between_cycles",
)
SAMPLE_FILES = ("classes.json", "train_indices.npy", "assign_indices.npy", "test_indices.npy")
METRICS = (
    ("accuracy", 100, "Accuracy (%)"),
    ("failed_fraction", 100, "Failed synapses (%)"),
    ("cumulative_mean_per_synapse", 1, "Mean cumulative updates per synapse"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scientific_fields(architecture):
    topology = ("kernel_size", "stride", "n_filters") if architecture == "local" else ("n_hidden",)
    return TASK_FIELDS + MODEL_FIELDS + topology


def read_config(path):
    config = read_json(path / "config.json")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config.json must contain an object")
    if "architecture" not in config:
        # Legacy local campaigns predate the architecture flag.
        config["architecture"] = (
            "diehl_cook" if config.get("model") == "DiehlAndCookConductanceSJ" else "local"
        )
    return config


@dataclass
class Campaign:
    path: Path
    config: dict
    rows: dict

    def series(self, key, cycles, scale=1):
        return np.array([self.rows.get(cycle, {}).get(key, np.nan) for cycle in cycles]) * scale


def load_campaign(path, last_cycle, *, complete=False):
    config = read_config(path)
    summary = read_json(path / "summary.json")
    rows = {}
    seen = set()
    if not isinstance(summary, list):
        raise ValueError(f"{path}: summary.json must contain a list")
    for row in summary:
        cycle = row.get("epoch")
        if type(cycle) is not int or cycle < 1 or cycle in seen:
            raise ValueError(f"{path}: invalid or duplicate cycle {cycle!r}")
        seen.add(cycle)
        if cycle > last_cycle:
            continue
        for key, _, _ in METRICS:
            value = row.get(key)
            if (type(value) not in (int, float) or not isfinite(value) or value < 0
                    or (key in ("accuracy", "failed_fraction") and value > 1)):
                raise ValueError(f"{path}: invalid {key} in cycle {cycle}: {value!r}")
        failed, total = row.get("cumulative_failed_synapses"), row.get("n_physical_plastic_synapses")
        if failed is not None and total is not None:
            if (type(failed) is not int or type(total) is not int or not 0 <= failed <= total
                    or total == 0 or not np.isclose(failed / total, row["failed_fraction"], rtol=0, atol=1e-8)):
                raise ValueError(f"{path}: inconsistent physical failure counts in cycle {cycle}")
        rows[cycle] = row
    if not rows:
        raise ValueError(f"{path}: no evaluated cycles through {last_cycle}")
    missing = sorted(set(range(1, last_cycle + 1)) - rows.keys())
    if complete and missing:
        raise ValueError(f"{path}: missing cycles {missing}")
    if missing:
        warnings.warn(f"{path}: missing cycles {missing}. Figure series leave gaps.", stacklevel=2)
    return Campaign(path, config, dict(sorted(rows.items())))


def check_settings(left, right, fields, *, strict=False):
    missing = [key for key in fields if key not in left.config or key not in right.config]
    changed = [key for key in fields if key not in missing and left.config[key] != right.config[key]]
    if changed:
        raise ValueError(f"{left.path} and {right.path}: different settings: {', '.join(changed)}")
    if missing:
        message = f"{left.path} and {right.path}: missing settings: {', '.join(missing)}"
        if strict:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)


def check_samples(left, right, cycles, *, strict=False):
    missing = 0
    for cycle in cycles:
        for name in SAMPLE_FILES:
            a = left.path / f"{cycle:02d}_{left.config.get('dataset', 'mnist')}" / name
            b = right.path / f"{cycle:02d}_{right.config.get('dataset', 'mnist')}" / name
            if not (a.is_file() and b.is_file()):
                missing += 1
                continue
            equal = (read_json(a) == read_json(b) if name.endswith(".json")
                     else np.array_equal(np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)))
            if not equal:
                raise ValueError(f"{left.path} and {right.path}: {name} differs in cycle {cycle}")
    if missing:
        message = f"{left.path} and {right.path}: missing {missing} class/index file pairs"
        if strict:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
