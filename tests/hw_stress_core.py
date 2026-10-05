"""Train one local Diehl--Cook SNN and record significant synaptic updates.

STDP is fully unsupervised. Dataset labels are used only after STDP training to
associate ordered pairs of output spikes (2-grams) with classes, as in Saunders
et al., "Locally Connected Spiking Neural Networks for Unsupervised Feature
Learning" (Neural Networks, 2019).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import DefaultDict, Dict, Iterator, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from network.local_DC_hw_aware import LocalDiehlAndCookConductanceSJ, poisson_encode

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


def make_datasets(args: argparse.Namespace):
    transform_steps = []
    if args.crop_size != 28:
        transform_steps.append(transforms.CenterCrop(args.crop_size))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)
    common = dict(root=args.data_dir, download=True, transform=transform)
    if args.dataset == "mnist":
        train = datasets.MNIST(train=True, **common)
        test = None if getattr(args, "train_only", False) else datasets.MNIST(train=False, **common)
        class_names = [str(i) for i in range(10)]
    elif args.dataset == "kmnist":
        train = datasets.KMNIST(train=True, **common)
        test = datasets.KMNIST(train=False, **common)
        class_names = [str(i) for i in range(10)]
    else:
        train = datasets.EMNIST(split="letters", train=True, **common)
        test = datasets.EMNIST(split="letters", train=False, **common)
        # TorchVision Letters targets are 1..26. Use A..J for ten classes.
        train = Subset(train, torch.where(train.targets <= 10)[0].tolist())
        test = Subset(test, torch.where(test.targets <= 10)[0].tolist())
        class_names = [chr(ord("A") + i) for i in range(10)]
    return train, test, class_names


def limited(dataset, limit: int):
    return dataset if limit <= 0 or limit >= len(dataset) else Subset(dataset, range(limit))


def loader(dataset, limit: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        limited(dataset, limit), batch_size=1, shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
    )


@contextmanager
def frozen_theta(network: LocalDiehlAndCookConductanceSJ) -> Iterator[None]:
    node = network.exc_neurons
    old_plus, old_tau = node.theta_plus, node.tau_theta
    node.theta_plus, node.tau_theta = 0.0, float("inf")
    try:
        yield
    finally:
        node.theta_plus, node.tau_theta = old_plus, old_tau


@torch.no_grad()
def encode(image: Tensor, args: argparse.Namespace, device: torch.device) -> Tensor:
    return poisson_encode(
        image.to(device, non_blocking=True), args.time_steps, args.max_rate_hz, 1.0
    )


def spike_sequence(ae: Tensor) -> List[int]:
    """Convert ``[T,1,N]`` spikes into a deterministic time-ordered sequence."""
    if ae.ndim == 2:
        ae = ae.unsqueeze(1)
    events = ae[:, 0].nonzero(as_tuple=False)
    # nonzero() is lexicographically ordered: time first, neuron id second.
    return [int(neuron) for neuron in events[:, 1].detach().cpu().tolist()]


@torch.no_grad()
def run_evaluation_sample(network, image, args, device):
    """Encode until output spikes occur or the retry budget is exhausted."""
    image = image.to(device, non_blocking=True)
    for attempt in range(args.max_retries + 1):
        spikes = poisson_encode(
            image, args.time_steps, args.max_rate_hz, 1.0)
        sequence = spike_sequence(network(spikes, learn=False)["Ae"])
        network.reset_state()
        if sequence:
            return sequence, attempt
    return [], args.max_retries


@torch.no_grad()
def train_unsupervised(network, train_loader, args, device):
    history = []
    physical = network.connection_mask
    for epoch in range(1, args.epochs + 1):
        epoch_start = network.significant_update_counts.clone()
        failures_at_start = int(network.failed_synapses[physical].sum())
        total_spikes = examples = active_neurons = silent_samples = 0
        progress = tqdm(train_loader, desc=f"Local STDP {epoch}/{args.epochs}")
        for image, _ in progress:
            output = network(encode(image, args, device), learn=True)
            sample_spikes = int(output["Ae"].sum().item())
            total_spikes += sample_spikes
            active_neurons += int(output["Ae"].sum(dim=(0, 1)).count_nonzero())
            silent_samples += int(sample_spikes == 0)
            examples += 1
            network.reset_state()
            progress.set_postfix(spikes=sample_spikes, mean=f"{total_spikes/examples:.1f}")
            if args.stress_save_every and examples % args.stress_save_every == 0:
                np.save(args.output_dir / f"significant_update_counts_epoch_{epoch:03d}_sample_{examples:06d}.npy",
                        network.significant_update_counts.cpu().numpy())
        counts = network.significant_update_counts
        np.save(args.output_dir / f"significant_update_counts_epoch_{epoch:03d}.npy",
                counts.cpu().numpy())
        history.append({
            "epoch": epoch, "training_examples": examples,
            "mean_excitatory_spikes": total_spikes / max(examples, 1),
            "mean_active_neurons": active_neurons / max(examples, 1),
            "silent_samples": silent_samples,
            "significant_updates_this_epoch": int((counts - epoch_start)[physical].sum()),
            "cumulative_significant_updates": int(counts[physical].sum()),
            "mean_updates_per_synapse": float(counts[physical].double().mean()),
            "max_updates_per_synapse": int(counts[physical].max()),
            "new_failed_synapses": int(network.failed_synapses[physical].sum()) - failures_at_start,
            "cumulative_failed_synapses": int(network.failed_synapses[physical].sum()),
        })
    return history


@torch.no_grad()
def build_ngram_tables(network, assign_loader, n_classes, args, device):
    pair_counts: DefaultDict[Tuple[int, int], np.ndarray] = defaultdict(
        lambda: np.zeros(n_classes, dtype=np.float64)
    )
    neuron_counts = np.zeros((network.n_neurons, n_classes), dtype=np.float64)
    examples = 0
    retry_stats = {"retried_samples": 0, "total_retries": 0,
                   "silent_after_retries": 0}
    with frozen_theta(network):
        for image, label in tqdm(assign_loader, desc="Building hard/soft 2-gram tables"):
            target = int(label.item())
            if args.dataset == "emnist_letters":
                target -= 1  # TorchVision EMNIST letters labels are 1..26.
            sequence, retries = run_evaluation_sample(
                network, image, args, device)
            retry_stats["retried_samples"] += int(retries > 0)
            retry_stats["total_retries"] += retries
            retry_stats["silent_after_retries"] += int(not sequence)
            for neuron in sequence:
                neuron_counts[neuron, target] += 1.0
            for pair in zip(sequence, sequence[1:]):
                pair_counts[pair][target] += 1.0
            examples += 1
    pair_labels = {pair: int(counts.argmax()) for pair, counts in pair_counts.items()}
    neuron_labels = neuron_counts.argmax(axis=1)
    neuron_labels[neuron_counts.sum(axis=1) == 0] = -1
    return pair_labels, neuron_labels, dict(pair_counts), neuron_counts, examples, retry_stats


def predict_2gram(sequence: Sequence[int], pair_counts, neuron_counts,
                  n_classes: int, soft: bool):
    votes = np.zeros(n_classes, dtype=np.float64)
    recognized = 0
    for pair in zip(sequence, sequence[1:]):
        counts = pair_counts.get(pair)
        if counts is None:
            continue
        if soft:
            votes += counts / counts.sum()
        else:
            votes[int(counts.argmax())] += 1.0
        recognized += 1
    used_fallback = recognized == 0
    if used_fallback:
        for neuron in sequence:
            counts = neuron_counts[neuron]
            if counts.sum() == 0:
                continue
            if soft:
                votes += counts / counts.sum()
            else:
                votes[int(counts.argmax())] += 1.0
    return int(votes.argmax()), votes, recognized, used_fallback


def classification_metrics(confusion: np.ndarray):
    total = int(confusion.sum())
    recalls = np.diag(confusion) / np.maximum(confusion.sum(axis=1), 1)
    precision = np.diag(confusion) / np.maximum(confusion.sum(axis=0), 1)
    f1 = 2 * precision * recalls / np.maximum(precision + recalls, 1e-12)
    return {
        "accuracy": float(np.trace(confusion) / max(total, 1)),
        "balanced_accuracy": float(recalls.mean()),
        "macro_f1": float(f1.mean()),
        "correct": int(np.trace(confusion)), "tested": total,
    }


@torch.no_grad()
def evaluate(network, test_loader, pair_counts, neuron_counts, n_classes, args, device):
    matrices = {
        "soft_2gram": np.zeros((n_classes, n_classes), dtype=np.int64),
    }
    details = {name: {"recognized_pairs": 0, "fallback_samples": 0,
                      "silent_samples": 0, "retried_samples": 0,
                      "total_retries": 0, "total_spikes": 0, "total_active_neurons": 0} for name in matrices}
    with frozen_theta(network):
        for image, label in tqdm(test_loader, desc="Hard + soft 2-gram test"):
            sequence, retries = run_evaluation_sample(
                network, image, args, device)
            target = int(label.item()) - (1 if args.dataset == "emnist_letters" else 0)
            for name, soft in (("soft_2gram", True),):
                prediction, _, recognized, fallback = predict_2gram(
                    sequence, pair_counts, neuron_counts, n_classes, soft)
                matrices[name][target, prediction] += 1
                details[name]["total_spikes"] += len(sequence)
                details[name]["total_active_neurons"] += len(set(sequence))
                details[name]["recognized_pairs"] += recognized
                details[name]["fallback_samples"] += int(fallback)
                details[name]["silent_samples"] += int(not sequence)
                details[name]["retried_samples"] += int(retries > 0)
                details[name]["total_retries"] += retries
    metrics = {name: {**classification_metrics(matrix), **details[name]}
               for name, matrix in matrices.items()}
    for values in metrics.values():
        values["mean_excitatory_spikes"] = values["total_spikes"] / max(values["tested"], 1)
        values["mean_active_neurons"] = values["total_active_neurons"] / max(values["tested"], 1)
    return metrics, matrices


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_local_maps(network, values: Tensor, path: Path, title: str,
                    max_neurons: int, cmap: str) -> None:
    values = values.detach().cpu()
    mask = network.connection_mask.detach().cpu()
    count = min(network.n_neurons, max_neurons)
    indices = np.linspace(0, network.n_neurons - 1, count, dtype=int)
    columns = int(np.ceil(np.sqrt(count)))
    rows = int(np.ceil(count / columns))
    valid = values[mask]
    lo, hi = float(valid.min()), float(valid.max())
    if hi <= lo:
        hi = lo + 1.0
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, neuron in zip(axes.flat, indices):
        image = np.full(network.n_input, np.nan, dtype=np.float32)
        connected = mask[neuron].numpy()
        image[connected] = values[neuron, connected].numpy()
        axis.imshow(image.reshape(network.input_shape), cmap=cmap,
                    norm=Normalize(lo, hi), interpolation="nearest")
    fig.suptitle(f"{title} (showing {count}/{network.n_neurons} neurons)")
    fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.08)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_aggregate_heatmap(network, values: Tensor, path: Path, title: str) -> None:
    values, mask = values.detach().cpu().float(), network.connection_mask.cpu()
    aggregate = (values * mask).sum(dim=0) / mask.sum(dim=0).clamp_min(1)
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(aggregate.reshape(network.input_shape), cmap="magma")
    axis.set_title(title)
    axis.axis("off")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(confusion, accuracy, class_names, path, method="2-gram"):
    normalized = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    size = max(7, len(class_names) * 0.42)
    fig, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    if len(class_names) <= 10:
        for true in range(len(class_names)):
            for pred in range(len(class_names)):
                value = normalized[true, pred]
                axis.text(pred, true, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > 0.5 else "black", fontsize=8)
    axis.set(title=f"{method} classification — accuracy {accuracy:.3%}",
             xlabel="Predicted", ylabel="True")
    axis.set_xticks(range(len(class_names)), class_names, rotation=90)
    axis.set_yticks(range(len(class_names)), class_names)
    fig.colorbar(image, ax=axis, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

