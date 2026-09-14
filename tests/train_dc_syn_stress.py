"""Train and evaluate the SpikingJelly Diehl-Cook SNN on MNIST.

Training is unsupervised: MNIST labels are never passed to STDP.  Labels are
used only afterwards to assign one class to each excitatory neuron.  Test
classification uses spike-count majority voting among those assigned neurons.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from network.spikingjelly_diehl_cook import DiehlAndCook2015SJ, poisson_encode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("./mnist_diehl_cook_results"))
    parser.add_argument("--n-neurons", type=int, default=100)
    parser.add_argument("--time-steps", type=int, default=350)
    parser.add_argument("--max-rate-hz", type=float, default=128.0)
    parser.add_argument("--train-limit", type=int, default=10_000)
    parser.add_argument("--assign-limit", type=int, default=10_000)
    parser.add_argument("--test-limit", type=int, default=2_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--nu-pre", type=float, default=1e-4)
    parser.add_argument("--nu-post", type=float, default=1e-2)
    parser.add_argument("--norm", type=float, default=78.4)
    parser.add_argument("--theta-plus", type=float, default=0.05)
    parser.add_argument(
        "--significant-update-threshold", type=float, default=0.01,
        help="Count a synapse update when its absolute weight movement, divided "
             "by (w_max - w_min), exceeds this value (default: 0.01)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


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
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    return torch.device(requested)


def limited_dataset(dataset, limit: int):
    if limit <= 0 or limit >= len(dataset):
        return dataset
    return Subset(dataset, range(limit))


def make_loader(dataset, limit: int, shuffle: bool, workers: int) -> DataLoader:
    # Batch size 1 is intentional.  The model has a single persistent theta per
    # neuron, so this reproduces the usual online Diehl-Cook training semantics.
    return DataLoader(
        limited_dataset(dataset, limit), batch_size=1, shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
    )


@contextmanager
def frozen_theta(network: DiehlAndCook2015SJ) -> Iterator[None]:
    """Use the learned theta during inference without changing it."""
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
        image.to(device, non_blocking=True),
        time_steps=args.time_steps,
        max_rate_hz=args.max_rate_hz,
        dt_ms=1.0,
    )


@torch.no_grad()
def train_unsupervised(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict]:
    history = []
    counter_history = []
    for epoch in range(1, args.epochs + 1):
        counts_before = network.significant_update_counts.clone()
        total_spikes = 0.0
        examples = 0
        progress = tqdm(loader, desc=f"STDP epoch {epoch}/{args.epochs}")
        for image, _ in progress:
            spikes = encode(image, args, device)
            output = network(spikes, learn=True)
            sample_spikes = float(output["Ae"].sum().item())
            total_spikes += sample_spikes
            examples += 1
            network.reset_state()
            progress.set_postfix(spikes=f"{sample_spikes:.0f}", mean=f"{total_spikes/examples:.1f}")

        row = {"epoch": epoch, "mean_excitatory_spikes": total_spikes / max(examples, 1)}
        history.append(row)
        cumulative = network.significant_update_counts.detach().cpu()
        epoch_counts = cumulative - counts_before.detach().cpu()
        # The .npy file preserves every synapse's cumulative counter at this
        # epoch, whereas the CSV gives a convenient epoch-level overview.
        np.save(args.output_dir / f"significant_update_counts_epoch_{epoch:03d}.npy",
                cumulative.numpy())
        counter_history.append({
            "epoch": epoch,
            "threshold": args.significant_update_threshold,
            "updates_this_epoch": int(epoch_counts.sum().item()),
            "cumulative_updates": int(cumulative.sum().item()),
            "synapses_updated_this_epoch": int((epoch_counts > 0).sum().item()),
            "cumulative_synapses_updated": int((cumulative > 0).sum().item()),
            "maximum_updates_per_synapse": int(cumulative.max().item()),
            "mean_updates_per_synapse": float(cumulative.float().mean().item()),
        })
    return history, counter_history


@torch.no_grad()
def assign_neuron_labels(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    """Assign each neuron to the class giving it the highest mean spike count."""
    class_spikes = torch.zeros(10, args.n_neurons, device=device)
    class_examples = torch.zeros(10, device=device)

    with frozen_theta(network):
        for image, label in tqdm(loader, desc="Assigning neuron labels"):
            output = network(encode(image, args, device), learn=False)
            counts = output["Ae"].sum(dim=(0, 1))
            target = int(label.item())
            class_spikes[target] += counts
            class_examples[target] += 1
            network.reset_state()

    mean_rates = class_spikes / class_examples.clamp_min(1).unsqueeze(1)
    assignments = mean_rates.argmax(dim=0)
    assignments[mean_rates.sum(dim=0) == 0] = -1
    return assignments, mean_rates


def majority_vote(
    spike_counts: Tensor,
    assignments: Tensor,
) -> Tuple[int, Tensor]:
    votes = spike_counts.new_zeros(10)

    for digit in range(10):
        mask = assignments == digit

        if mask.any():
            # Mean activity prevents labels with more assigned neurons
            # from automatically receiving more votes.
            votes[digit] = spike_counts[mask].mean()

    return int(votes.argmax().item()), votes


@torch.no_grad()
def evaluate(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    assignments: Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[float, np.ndarray]:
    confusion = np.zeros((10, 10), dtype=np.int64)
    correct = total = 0

    with frozen_theta(network):
        progress = tqdm(loader, desc="Majority-vote test")
        for image, label in progress:
            output = network(encode(image, args, device), learn=False)
            counts = output["Ae"].sum(dim=(0, 1))
            prediction, _ = majority_vote(counts, assignments)
            target = int(label.item())
            confusion[target, prediction] += 1
            correct += int(prediction == target)
            total += 1
            network.reset_state()
            progress.set_postfix(accuracy=f"{correct / total:.3f}")
    return correct / max(total, 1), confusion


def plot_weight_heatmap(network: DiehlAndCook2015SJ, output_path: Path) -> None:
    weights = network.input_exc.weight.detach().cpu().reshape(-1, 28, 28).numpy()
    columns = int(np.ceil(np.sqrt(len(weights))))
    rows = int(np.ceil(len(weights) / columns))
    lo, hi = float(weights.min()), float(weights.max())
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index < len(weights):
            axis.imshow(weights[index], cmap="hot", norm=Normalize(lo, hi))
    fig.suptitle("Learned input → excitatory weights", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.08)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_significant_update_heatmap(
    network: DiehlAndCook2015SJ, output_path: Path
) -> None:
    """Plot cumulative significant-update counts as one map per hidden neuron."""
    counts = network.significant_update_counts.detach().cpu().reshape(-1, 28, 28).numpy()
    columns = int(np.ceil(np.sqrt(len(counts))))
    rows = int(np.ceil(len(counts) / columns))
    hi = max(float(counts.max()), 1.0)
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index < len(counts):
            axis.imshow(counts[index], cmap="hot", norm=Normalize(0.0, hi))
    fig.suptitle("Cumulative significant updates per input synapse", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.08)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_significant_update_histogram(
    network: DiehlAndCook2015SJ, output_path: Path
) -> None:
    """Plot the distribution of cumulative update counts across all synapses."""
    counts = network.significant_update_counts.detach().cpu().numpy().ravel()
    maximum = int(counts.max()) if counts.size else 0

    # Use exact integer-centered bins for modest counter ranges and a bounded
    # number of bins for long training runs, where counts may become large.
    if maximum <= 100:
        bins = np.arange(-0.5, maximum + 1.5, 1.0)
    else:
        bins = 100

    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.hist(counts, bins=bins, color="darkorange", edgecolor="black", linewidth=0.4)
    axis.set(
        title="Distribution of cumulative significant updates per synapse",
        xlabel="Significant-update count",
        ylabel="Number of input → excitatory synapses",
    )
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(confusion: np.ndarray, accuracy: float, output_path: Path) -> None:
    row_sum = confusion.sum(axis=1, keepdims=True)
    normalized = np.zeros_like(confusion, dtype=np.float64)
    np.divide(confusion, row_sum, out=normalized, where=row_sum != 0)
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for true_label in range(10):
        for predicted in range(10):
            value = normalized[true_label, predicted]
            axis.text(predicted, true_label, f"{value:.2f}", ha="center", va="center",
                      color="white" if value > 0.5 else "black", fontsize=8)
    axis.set(title=f"Majority-vote classification — accuracy {accuracy:.3%}",
             xlabel="Predicted label", ylabel="True label")
    axis.set_xticks(range(10))
    axis.set_yticks(range(10))
    fig.colorbar(image, ax=axis, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_label_distribution(assignments: Tensor, output_path: Path) -> None:
    values = assignments.detach().cpu().numpy()
    counts = np.array([(values == digit).sum() for digit in range(10)])
    unassigned = int((values < 0).sum())
    fig, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(range(10), counts, color=plt.cm.tab10.colors)
    axis.bar_label(bars)
    axis.set(title=f"Excitatory-neuron label distribution (unassigned: {unassigned})",
             xlabel="Assigned MNIST label", ylabel="Number of neurons")
    axis.set_xticks(range(10))
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_history(history: list[dict], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "mean_excitatory_spikes"))
        writer.writeheader()
        writer.writerows(history)


def save_significant_update_history(history: list[dict], output_path: Path) -> None:
    fieldnames = (
        "epoch", "threshold", "updates_this_epoch", "cumulative_updates",
        "synapses_updated_this_epoch", "cumulative_synapses_updated",
        "maximum_updates_per_synapse", "mean_updates_per_synapse",
    )
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()
    train_set = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)
    train_loader = make_loader(train_set, args.train_limit, True, args.num_workers)
    assign_loader = make_loader(train_set, args.assign_limit, False, args.num_workers)
    test_loader = make_loader(test_set, args.test_limit, False, args.num_workers)

    network = DiehlAndCook2015SJ(
        n_input=28 * 28,
        n_neurons=args.n_neurons,
        nu=(args.nu_pre, args.nu_post),
        norm=args.norm,
        theta_plus=args.theta_plus,
        significant_update_threshold=args.significant_update_threshold,
    ).to(device)

    print(f"Device: {device}")
    print(f"Train/assign/test: {len(train_loader)}/{len(assign_loader)}/{len(test_loader)}")
    history, significant_update_history = train_unsupervised(
        network, train_loader, args, device
    )
    assignments, mean_rates = assign_neuron_labels(network, assign_loader, args, device)
    accuracy, confusion = evaluate(network, test_loader, assignments, args, device)

    checkpoint = {
        "model_state_dict": network.state_dict(),
        "assignments": assignments.cpu(),
        "mean_class_rates": mean_rates.cpu(),
        "args": vars(args),
        "accuracy": accuracy,
        "confusion_matrix": confusion,
    }
    torch.save(checkpoint, args.output_dir / "diehl_cook_mnist.pth")
    save_history(history, args.output_dir / "training_history.csv")
    save_significant_update_history(
        significant_update_history,
        args.output_dir / "significant_update_history.csv",
    )
    plot_weight_heatmap(network, args.output_dir / "weight_heatmap.png")
    plot_significant_update_heatmap(
        network, args.output_dir / "significant_update_heatmap.png"
    )
    plot_significant_update_histogram(
        network, args.output_dir / "significant_update_histogram.png"
    )
    plot_confusion(confusion, accuracy, args.output_dir / "majority_vote_confusion.png")
    plot_label_distribution(assignments, args.output_dir / "neuron_label_distribution.png")

    metrics = {
        "accuracy": accuracy,
        "correct": int(np.trace(confusion)),
        "tested": int(confusion.sum()),
        "assigned_neurons": int((assignments >= 0).sum().item()),
        "unassigned_neurons": int((assignments < 0).sum().item()),
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
