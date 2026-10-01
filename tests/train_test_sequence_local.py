"""Continual local Diehl--Cook training: MNIST -> KMNIST -> EMNIST A--J.

The same model, learned weights, adaptive thresholds, and synaptic update
counters persist across stages. Each stage builds a new ten-class soft 2-gram
readout from that dataset's own (possibly remapped) training split. Remapping
swaps complete receptive-field groups, then permutes pixels inside each assigned
field. Fixed network routing is shared by training, assignment and testing.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from network.local_spikingjelly_diehl_cook import LocalDiehlAndCookSJ
from remapping.remap import remap_local_fields
from tests import train_test_stress_local as core


DATASETS = ("mnist", "kmnist", "emnist_letters")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remap-method", choices=("no_remap", "random", "spread_stress"), required=True)
    p.add_argument("--rounds", type=int, default=1,
                   help="Repeat the MNIST -> KMNIST -> EMNIST A-J sequence this many times")
    p.add_argument("--data-dir", type=Path, default=Path("datasets"))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--crop-size", type=int, default=20)
    p.add_argument("--kernel-size", type=int, default=12)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--n-filters", type=int, default=25)
    p.add_argument("--time-steps", type=int, default=250)
    p.add_argument("--max-rate-hz", type=float, default=60.0)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--assign-limit", type=int, default=0)
    p.add_argument("--test-limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1, help="Epochs per dataset")
    p.add_argument("--nu-pre", type=float, default=1e-4)
    p.add_argument("--nu-post", type=float, default=1e-2)
    p.add_argument("--norm", type=float, default=None)
    p.add_argument("--theta-plus", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=100.0)
    p.add_argument("--tau-theta", type=float, default=1e7)
    p.add_argument("--theta-scale", type=float, default=0.25,
                   help="Applied only to assignment/testing; training theta is preserved")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--local-inhibition", type=float, default=17.5)
    p.add_argument("--significant-update-threshold", type=float, default=0.01)
    p.add_argument("--failure-mode", choices=("none", "hrs", "lrs"), default="none",
                   help="HRS sticks at w_min; LRS sticks at w_max")
    p.add_argument("--failure-after-updates", type=int, default=1000)
    p.add_argument("--stress-save-every", type=int, default=10000)
    p.add_argument("--activity-samples", type=int, default=1000,
                   help="Unremapped training images used to estimate input activity")
    p.add_argument("--max-plotted-neurons", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = (Path("results/local_sequence") / args.remap_method
                           if args.failure_mode == "none" else
                           Path("results/local_sequence") / args.failure_mode / args.remap_method)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error(f"Output directory must be empty: {args.output_dir}")
    if args.epochs <= 0 or args.activity_samples <= 0 or args.rounds <= 0 or args.failure_after_updates <= 0:
        p.error("--epochs, --activity-samples, --rounds and --failure-after-updates must be positive")
    if args.stress_save_every < 0 or args.max_retries < 0 or args.theta_scale < 0:
        p.error("Stress save interval, retries and theta scale must be nonnegative")
    if args.crop_size <= 0 or args.kernel_size > args.crop_size:
        p.error("Invalid input size or kernel size")
    return args


def pixel_stress(network: LocalDiehlAndCookSJ) -> np.ndarray:
    """Mean cumulative significant updates over physical synapses per input."""
    counts = network.significant_update_counts.detach().cpu().numpy()
    mask = network.connection_mask.detach().cpu().numpy()
    fanout = mask.sum(axis=0)
    return (counts * mask).sum(axis=0) / np.maximum(fanout, 1)


def save_histogram(directory: Path, incremental: np.ndarray, cumulative: np.ndarray,
                   physical: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, values, title in zip(
        axes, (incremental[physical], cumulative[physical]),
        ("Updates on this dataset", "Cumulative updates since MNIST"),
    ):
        ax.hist(values, bins=50, color="#315a9e", edgecolor="white", linewidth=0.3)
        ax.set(title=title, xlabel="Significant updates per physical synapse",
               ylabel="Number of synapses")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(directory / "significant_update_histogram.png", dpi=220)
    plt.close(fig)


def save_summary(directory: Path, rows: list[dict]) -> None:
    with (directory / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    core.seed_everything(args.seed)
    device = core.choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir = args.output_dir
    with (experiment_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump({**vars(args), "data_dir": str(args.data_dir),
                   "output_dir": str(experiment_dir), "dataset_order": DATASETS, "remapping_scope": "field_groups_then_local_pixels"},
                  file, indent=2)
    network = LocalDiehlAndCookSJ(
        input_shape=(args.crop_size, args.crop_size), kernel_size=args.kernel_size,
        stride=args.stride, n_filters=args.n_filters, local_inh=args.local_inhibition,
        nu=(args.nu_pre, args.nu_post), norm=args.norm, theta_plus=args.theta_plus,
        tau=args.tau, tau_theta=args.tau_theta,
        significant_update_threshold=args.significant_update_threshold,
        failure_mode=args.failure_mode, failure_after_updates=args.failure_after_updates,
    ).to(device)
    physical = network.connection_mask.detach().cpu().numpy()
    summary = []

    for stage, dataset_name in enumerate(DATASETS * args.rounds, start=1):
        args.dataset = dataset_name
        stage_dir = experiment_dir / f"{stage:02d}_{dataset_name}"
        stage_dir.mkdir()
        args.output_dir = stage_dir  # Reuse training snapshots in this stage directory.
        train_set, test_set, class_names = core.make_datasets(args)
        # Rows index physical location groups; columns index their input slots.
        field_pixels = np.stack([
            np.flatnonzero(physical[location * network.n_filters])
            for location in range(network.n_locations)
        ])
        counts = network.significant_update_counts.detach().cpu().numpy()
        field_wear = np.stack([
            counts[location * network.n_filters:(location + 1) * network.n_filters,
                   field_pixels[location]].mean(axis=0)
            for location in range(network.n_locations)
        ])
        # First stage stays identical across strategies; later mappings are
        # absolute source-image routes, not compositions of earlier routes.
        mode = "no_remap" if stage == 1 else args.remap_method
        routing = remap_local_fields(
            train_set, field_pixels, field_wear, mode=mode,
            n_samples=min(args.activity_samples, len(train_set)),
            seed=args.seed + stage, input_size=args.crop_size,
        )
        network.set_input_routes(routing["input_routes"])
        for name, values in routing.items():
            np.save(stage_dir / f"{name}.npy", values)
        np.save(stage_dir / "physical_field_pixels.npy", field_pixels)
        np.save(stage_dir / "reference_pixel_stress.npy", pixel_stress(network))
        start_counts = network.significant_update_counts.detach().cpu().numpy().copy()
        start_failed = network.failed_synapses.detach().cpu().numpy().copy()
        train_loader = core.loader(train_set, args.train_limit, True, args.num_workers)
        assign_loader = core.loader(train_set, args.assign_limit, False, args.num_workers)
        test_loader = core.loader(test_set, args.test_limit, False, args.num_workers)
        print(f"Stage {stage}/{len(DATASETS) * args.rounds}: {dataset_name}, remap="
              f"{'identity' if stage == 1 else args.remap_method}, "
              f"train/assign/test={len(train_loader)}/{len(assign_loader)}/{len(test_loader)}")
        history = core.train_unsupervised(network, train_loader, args, device)
        end_counts = network.significant_update_counts.detach().cpu().numpy().copy()
        end_failed = network.failed_synapses.detach().cpu().numpy().copy()
        incremental = end_counts - start_counts
        np.save(stage_dir / "incremental_significant_updates.npy", incremental)
        np.save(stage_dir / "cumulative_significant_updates.npy", end_counts)
        np.save(stage_dir / "failed_synapses.npy", end_failed)
        np.save(stage_dir / "connection_mask.npy", physical)
        save_histogram(stage_dir, incremental, end_counts, physical)

        # Rebuild a readout for this dataset, using the same permutation on
        # assignment and test images. Restore theta before continuing training.
        original_theta = network.exc_neurons.theta.detach().clone()
        with torch.no_grad():
            network.exc_neurons.theta.mul_(args.theta_scale)
        try:
            pair_labels, neuron_labels, pair_counts, neuron_counts, n_assigned, retry_stats = (
                core.build_ngram_tables(network, assign_loader, len(class_names), args, device)
            )
            eval_metrics, matrices = core.evaluate(
                network, test_loader, pair_counts, neuron_counts,
                len(class_names), args, device,
            )
        finally:
            with torch.no_grad():
                network.exc_neurons.theta.copy_(original_theta)
        result = eval_metrics["soft_2gram"]
        np.save(stage_dir / "soft_2gram_confusion.npy", matrices["soft_2gram"])
        np.save(stage_dir / "two_gram_labels.npy",
                np.asarray([(a, b, label) for (a, b), label in pair_labels.items()],
                           dtype=np.int64).reshape(-1, 3))
        np.save(stage_dir / "neuron_fallback_labels.npy", neuron_labels)
        core.save_csv(history, stage_dir / "training_history.csv")
        core.plot_confusion(matrices["soft_2gram"], result["accuracy"], class_names,
                            stage_dir / "soft_2gram_confusion.png", "Soft 2-gram")
        core.plot_local_maps(network, network.input_exc.weight,
                             stage_dir / "local_weight_heatmaps.png", "Learned local receptive fields",
                             args.max_plotted_neurons, "hot")
        row = {
            "stage": stage, "dataset": dataset_name,
            "round": (stage - 1) // len(DATASETS) + 1,
            "remap_method": "identity" if stage == 1 else args.remap_method,
            "failure_mode": args.failure_mode,
            "failure_after_updates": args.failure_after_updates,
            "accuracy": result["accuracy"], "balanced_accuracy": result["balanced_accuracy"],
            "macro_f1": result["macro_f1"], "tested": result["tested"],
            "assignment_examples": n_assigned,
            "learned_two_grams": len(pair_labels),
            "incremental_significant_updates": int(incremental[physical].sum()),
            "cumulative_significant_updates": int(end_counts[physical].sum()),
            "incremental_mean_per_synapse": float(incremental[physical].mean()),
            "cumulative_mean_per_synapse": float(end_counts[physical].mean()),
            "new_failed_synapses": int((end_failed & ~start_failed & physical).sum()),
            "cumulative_failed_synapses": int((end_failed & physical).sum()),
            "failed_fraction": float((end_failed & physical).sum() / physical.sum()),
            "theta_scale_for_evaluation": args.theta_scale,
        }
        with (stage_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump({**row, "soft_2gram": result,
                       "assignment_retry_stats": retry_stats,
                       "class_names": class_names}, file, indent=2)
        with (stage_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump({**vars(args), "data_dir": str(args.data_dir),
                       "output_dir": str(stage_dir), "dataset_order": DATASETS,
                       "emnist_letters_subset": "A-J" if dataset_name == "emnist_letters" else None}, file, indent=2)
        torch.save({"model_state_dict": network.state_dict(), "stage": stage,
                    "dataset": dataset_name, "args": vars(args),
                    "class_names": class_names, "accuracy": result["accuracy"]},
                   stage_dir / "local_diehl_cook.pth")
        summary.append(row)
        save_summary(experiment_dir, summary)
        print(f"{dataset_name}: soft 2-gram accuracy {result['accuracy']:.3%}; "
              f"failed {row['cumulative_failed_synapses']:,}/{network.n_physical_synapses:,}; "
              f"updates on stage {row['incremental_significant_updates']:,}")
    print(f"Results saved in: {experiment_dir.resolve()}")


if __name__ == "__main__":
    main()
