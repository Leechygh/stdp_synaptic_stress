#!/usr/bin/env python3
"""Compare input pixel activity with incremental synaptic stress in MNIST runs.

Pass the directory containing 01_mnist, 02_mnist, etc., and its config.json.
Uses the original MNIST training IDX images already downloaded by the repo.
Requires NumPy and SciPy. No training or checkpoint loading is needed.

Activity is the expected input spike count per training image, computed from
the configured Poisson encoder and center crop. Stress is the number of
significant STDP updates during the cycle. Updates are attributed to the
source pixel routed to each physical synapse in that cycle. The primary
correlations use mean updates per routed synapse, including failed synapses.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import struct

import numpy as np
from scipy.stats import rankdata


def read_json(path):
    return json.loads(path.read_text())


def mnist_images(data_dir, config_path, config):
    """Read IDX images from a dataset root or the MNIST/raw directory."""
    if data_dir is None:
        configured = Path(config.get("data_dir", "datasets")).expanduser()
        roots = [configured, *(p / configured for p in config_path.resolve().parents)]
    else:
        roots = [data_dir.expanduser()]
    stem = "train-images-idx3-ubyte"
    for root in dict.fromkeys(roots):
        for folder in (root / "MNIST" / "raw", root / "raw", root):
            for name in (stem, stem + ".gz"):
                path = folder / name
                if path.is_file():
                    opener = gzip.open if path.suffix == ".gz" else open
                    with opener(path, "rb") as stream:
                        header = stream.read(16)
                        payload = stream.read()
                    if len(header) != 16:
                        raise ValueError(f"{path}: incomplete MNIST image header")
                    magic, n, height, width = struct.unpack(">4I", header)
                    if magic != 2051 or (height, width) != (28, 28) or len(payload) != n * 28 * 28:
                        raise ValueError(f"{path}: invalid MNIST training IDX images")
                    return np.frombuffer(payload, dtype=np.uint8).reshape(n, height, width)
    raise FileNotFoundError(
        f"Could not find {stem}[.gz]. Pass --data-dir pointing to the original "
        "dataset root (e.g. datasets) or its MNIST/raw directory."
    )


def cycle_directories(run, limit):
    stages = {}
    for folder in run.glob("*_mnist"):
        number = folder.name.removesuffix("_mnist")
        if folder.is_dir() and number.isdecimal():
            epoch = int(number)
            if epoch < 1 or (limit is not None and epoch > limit):
                continue
            if epoch in stages:
                raise ValueError(f"Multiple directories for cycle {epoch} in {run}")
            stages[epoch] = folder
    if not stages:
        raise ValueError(f"No cycle directories (e.g. 01_mnist) found in {run}")
    last = limit if limit is not None else max(stages)
    missing = sorted(set(range(1, last + 1)) - stages.keys())
    if missing:
        raise ValueError(f"Missing cycle directories in {run}: {missing}")
    return sorted(stages.items())


def load_array(folder, name):
    return np.load(folder / f"{name}.npy", allow_pickle=False)


def update_counts(values, mask, path):
    if (values.shape != mask.shape or not np.issubdtype(values.dtype, np.integer)
            or (values < 0).any() or values[~mask].any()):
        raise ValueError(f"{path}: invalid significant-update counts for this connection mask")
    return values.astype(np.int64, copy=False)


def incremental_stress(folder, mask, previous, metrics):
    increment_path = folder / "incremental_significant_updates.npy"
    cumulative_path = folder / "cumulative_significant_updates.npy"
    if cumulative_path.is_file():
        cumulative = update_counts(
            load_array(folder, "cumulative_significant_updates"), mask, cumulative_path
        )
        difference = cumulative - previous
        if (difference < 0).any():
            raise ValueError(f"{folder}: cumulative stress decreased between cycles")
    else:
        difference = None
    if increment_path.is_file():
        increment = update_counts(
            load_array(folder, "incremental_significant_updates"), mask, increment_path
        )
        if difference is not None and not np.array_equal(increment, difference):
            raise ValueError(f"{folder}: incremental counts disagree with cumulative differences")
    elif difference is not None:
        increment = difference
    else:
        raise FileNotFoundError(f"{folder}: need incremental or cumulative significant-update arrays")
    recorded = metrics.get("incremental_significant_updates")
    if recorded is not None and int(increment.sum()) != recorded:
        raise ValueError(f"{folder}: update count disagrees with metrics.json")
    return increment, previous + increment


def source_pixels(folder, epoch, mask, config, metrics):
    """Pair routes with true entries in the dense physical mask, row by row."""
    physical = np.nonzero(mask)[1]
    n_slots = int(mask[0].sum())
    if n_slots == 0 or np.any(mask.sum(axis=1) != n_slots):
        raise ValueError(f"{folder}: expected the same number of physical slots per neuron")
    physical = physical.reshape(mask.shape[0], n_slots)
    route_path = folder / "input_routes.npy"
    if not route_path.is_file():
        policy_path = folder / "remap_policy.json"
        if policy_path.is_file():
            effective_method = read_json(policy_path)["effective_method"]
        else:
            effective_method = metrics.get("remap_method", config.get("remap_method"))
        if epoch == 1 or effective_method in {"identity", "no_remap"}:
            return physical.ravel()
        raise FileNotFoundError(f"{route_path}: required to align stress for a remapped cycle")

    routes = load_array(folder, "input_routes")
    if config["architecture"] == "local":
        filters = int(config["n_filters"])
        if routes.shape == (mask.shape[0] // filters, n_slots):
            routes = np.repeat(routes, filters, axis=0)
    if (routes.shape != physical.shape or not np.issubdtype(routes.dtype, np.integer)
            or (routes < 0).any() or (routes >= mask.shape[1]).any()
            or np.any(np.diff(np.sort(routes, axis=1), axis=1) == 0)):
        raise ValueError(f"{route_path}: invalid source pixel mapping")
    return routes.astype(np.intp, copy=False).ravel()


def pixel_activity(folder, images, size, config, metrics):
    indices = load_array(folder, "train_indices")
    expected = metrics.get("training_examples", config.get("train_limit"))
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or not indices.size or (indices < 0).any() or (indices >= len(images)).any()
            or np.unique(indices).size != indices.size
            or (expected is not None and indices.size != expected)):
        raise ValueError(f"{folder}/train_indices.npy: invalid MNIST training subset")
    offset = round((images.shape[1] - size) / 2)
    cropped = images[:, offset:offset + size, offset:offset + size][indices]
    intensity = cropped.astype(np.float64) / 255.0
    probabilities = np.minimum(intensity * (float(config["max_rate_hz"]) / 1000.0), 1.0)
    activity = probabilities.mean(axis=0).ravel() * int(config["time_steps"])
    return intensity.mean(axis=0).ravel(), activity, indices.size


def correlations(x, y):
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    pearson = np.corrcoef(x, y)[0, 1]
    spearman = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
    return pearson, spearman


def analyze(run, config_path, data_dir, limit):
    config = read_json(config_path)
    if config["dataset"] != "mnist":
        raise ValueError("This script expects an MNIST life-cycle campaign")
    if "architecture" not in config:
        # Older campaigns recorded the network class instead.
        config["architecture"] = {
            "LocalDiehlAndCookConductanceSJ": "local",
            "DiehlAndCookConductanceSJ": "diehl_cook",
        }.get(config.get("model"))
    if config["architecture"] not in {"local", "diehl_cook"}:
        raise ValueError(f"{config_path}: expected a local or Diehl–Cook architecture or model")
    size = int(config["crop_size"])
    rate = float(config["max_rate_hz"])
    if not 1 <= size <= 28 or int(config["time_steps"]) <= 0 or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid crop size or Poisson encoder settings in config")
    config_keys = ("dataset", "architecture", "crop_size", "time_steps", "max_rate_hz")
    if config["architecture"] == "local":
        config_keys += ("kernel_size", "stride", "n_filters")
        if int(config["n_filters"]) < 1:
            raise ValueError("Invalid n_filters in config")
    else:
        config_keys += ("n_hidden",)
    stages = cycle_directories(run, limit)
    images = mnist_images(data_dir, config_path, config)
    summary_rows, pixel_rows = [], []
    previous_mask = None
    for epoch, folder in stages:
        stage_config_path = folder / "config.json"
        if stage_config_path.is_file():
            saved = read_json(stage_config_path)
            mismatch = [
                key for key in config_keys
                if key in config and key in saved and config[key] != saved[key]
            ]
            if mismatch:
                raise ValueError(f"{stage_config_path}: supplied config disagrees on {', '.join(mismatch)}")
        metrics_path = folder / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.is_file() else {}
        mask = load_array(folder, "connection_mask")
        if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[1] != size**2 or not mask.shape[0]:
            raise ValueError(f"{folder}: connection mask incompatible with config crop size")
        if previous_mask is None:
            previous = np.zeros(mask.shape, dtype=np.int64)
        elif not np.array_equal(mask, previous_mask):
            raise ValueError(f"{folder}: physical connectivity changed during the campaign")
        previous_mask = mask
        updates, previous = incremental_stress(folder, mask, previous, metrics)
        sources = source_pixels(folder, epoch, mask, config, metrics)
        mean_intensity, activity, n_images = pixel_activity(folder, images, size, config, metrics)

        n_synapses = np.bincount(sources, minlength=size**2)
        total = np.zeros(size**2, dtype=np.int64)
        np.add.at(total, sources, updates[mask])
        connected = n_synapses > 0
        mean = np.full(size**2, np.nan)
        np.divide(total, n_synapses, out=mean, where=connected)
        pearson, spearman = correlations(activity[connected], mean[connected])
        pearson_total, spearman_total = correlations(activity[connected], total[connected])
        summary_rows.append({
            "epoch": epoch,
            "training_images": n_images,
            "connected_pixels": int(connected.sum()),
            "significant_updates": int(total.sum()),
            "pearson_r": pearson,
            "spearman_rho": spearman,
            "pearson_r_total_updates": pearson_total,
            "spearman_rho_total_updates": spearman_total,
        })
        for i in range(size**2):
            row, col = divmod(i, size)
            pixel_rows.append({
                "epoch": epoch,
                "row": row,
                "col": col,
                "mean_pixel_intensity": mean_intensity[i],
                "expected_input_spikes_per_image": activity[i],
                "routed_synapses": n_synapses[i],
                "significant_updates": total[i],
                "mean_updates_per_routed_synapse": mean[i],
            })
    return summary_rows, pixel_rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Results directory containing the cycle folders")
    parser.add_argument("config", type=Path, help="Network configuration JSON")
    parser.add_argument("--data-dir", type=Path, help="Override the configured MNIST dataset directory")
    parser.add_argument("--epochs", type=int, help="Analyze exactly the first N cycles (default: all saved cycles)")
    parser.add_argument("--out", type=Path, help="Output directory (default: RUN/pixel_stress_analysis)")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        summary, pixels = analyze(args.run, args.config, args.data_dir, args.epochs)
        out = args.out or args.run / "pixel_stress_analysis"
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "epoch_correlations.csv", summary)
        write_csv(out / "epoch_pixel_distributions.csv", pixels)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Analyzed {len(summary)} cycles. CSV files written to {out}")


if __name__ == "__main__":
    main()
