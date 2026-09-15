"""Compare input-remapping strategies for Diehl-Cook synaptic stress.

Each trial models one complete physical-array lifetime:

1. Train one root network once and record its physical synaptic stress.
2. Fork that common stress state into no-remap, random-remap, and
   stress-aware trajectories.
3. Perform multiple successive reset/remap/retrain cycles. Logical weights are
   reset before every cycle, but each strategy retains its own cumulative
   physical-stress counters.

Within a cycle, all strategies start from exactly the same logical state and
use the same examples, sample order, and Poisson draws. Only input remapping
differs. Multiple trials create independent roots for statistical replication.
"""

from __future__ import annotations


import argparse
import copy
import csv
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from tqdm import tqdm
from medmnist import OCTMNIST, TissueMNIST


from network.diehl_cook import DiehlAndCook2015SJ, poisson_encode
from remapping.remap import RemappedDataset, prepare_image, remap_inputs


BRANCHES = ("no_remap", "random", "spread_stress")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    train_factory: Callable[[Path], Dataset]
    test_factory: Callable[[Path], Dataset]
    n_classes: int


@dataclass(frozen=True)
class DatasetPair:
    train: Dataset
    test: Dataset
    n_classes: int


class PreparedDataset(Dataset):
    """Convert every source image to a normalized [1, 28, 28] tensor."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if isinstance(sample, tuple):
            return (prepare_image(sample[0]), *sample[1:])
        if isinstance(sample, list):
            return [prepare_image(sample[0]), *sample[1:]]
        return prepare_image(sample)


def dataset_specs() -> list[DatasetSpec]:
    """Downloadable grayscale datasets with at least 60,000 training images."""
    return [
        DatasetSpec(
            "mnist",
            lambda root: datasets.MNIST(
                root=root,
                train=True,
                download=True,
            ),
            lambda root: datasets.MNIST(
                root=root,
                train=False,
                download=True,
            ),
            10,
        ),
        DatasetSpec(
            "fashion_mnist",
            lambda root: datasets.FashionMNIST(
                root=root,
                train=True,
                download=True,
            ),
            lambda root: datasets.FashionMNIST(
                root=root,
                train=False,
                download=True,
            ),
            10,
        ),
        DatasetSpec(
            "kmnist",
            lambda root: datasets.KMNIST(
                root=root,
                train=True,
                download=True,
            ),
            lambda root: datasets.KMNIST(
                root=root,
                train=False,
                download=True,
            ),
            10,
        ),
        DatasetSpec(
            "emnist_letters",
            lambda root: datasets.EMNIST(
                root=root,
                split="letters",
                train=True,
                download=True,
                target_transform=lambda label: label - 1,
            ),
            lambda root: datasets.EMNIST(
                root=root,
                split="letters",
                train=False,
                download=True,
                target_transform=lambda label: label - 1,
            ),
            26,
        ),
        DatasetSpec(
            "tissue_mnist",
            lambda root: TissueMNIST(
                root=str(root / "MedMNIST"),
                split="train",
                download=True,
            ),
            lambda root: TissueMNIST(
                root=str(root / "MedMNIST"),
                split="test",
                download=True,
            ),
            8,
        ),
        DatasetSpec(
            "oct_mnist",
            lambda root: OCTMNIST(
                root=str(root / "MedMNIST"),
                split="train",
                download=True,
            ),
            lambda root: OCTMNIST(
                root=str(root / "MedMNIST"),
                split="test",
                download=True,
            ),
            4,
        ),
    ]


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
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def load_dataset_pool(data_dir: Path) -> dict[str, DatasetPair]:
    """Download datasets, retaining the usable ones if one source fails."""
    pool: dict[str, DatasetPair] = {}
    failures: dict[str, str] = {}

    for spec in dataset_specs():
        try:
            print(f"Loading dataset: {spec.name}")
            pool[spec.name] = DatasetPair(
                train=PreparedDataset(spec.train_factory(data_dir)),
                test=PreparedDataset(spec.test_factory(data_dir)),
                n_classes=spec.n_classes,
            )
        except Exception as error:  # one unavailable mirror must not kill a run
            failures[spec.name] = f"{type(error).__name__}: {error}"
            print(f"Skipping {spec.name}: {failures[spec.name]}")

    if len(pool) < 2:
        details = "\n".join(f"  {k}: {v}" for k, v in failures.items())
        raise RuntimeError(
            "At least two datasets are required, but fewer than two loaded.\n"
            + details
        )

    print("Available datasets:", ", ".join(pool))
    return pool


def select_fixed_subset(dataset: Dataset, limit: int, seed: int) -> Subset:
    """Choose a deterministic subset; every branch receives the same indices."""
    count = len(dataset) if limit <= 0 else min(limit, len(dataset))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:count].tolist()
    return Subset(dataset, indices)


def make_loader(dataset: Dataset, seed: int, workers: int) -> DataLoader:
    """Create a reproducibly shuffled online-learning loader."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_network(args: argparse.Namespace, device: torch.device):
    return DiehlAndCook2015SJ(
        n_input=28 * 28,
        n_neurons=args.n_neurons,
        nu=(args.nu_pre, args.nu_post),
        norm=args.norm,
        theta_plus=args.theta_plus,
        significant_update_threshold=args.significant_update_threshold,
    ).to(device)


@torch.no_grad()
def train_one_epoch(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    description: str,
) -> dict[str, float]:
    total_spikes = 0.0
    examples = 0

    progress = tqdm(loader, desc=description)
    for batch in progress:
        image = batch[0] if isinstance(batch, (tuple, list)) else batch
        encoded = poisson_encode(
            image.to(device, non_blocking=True),
            time_steps=args.time_steps,
            max_rate_hz=args.max_rate_hz,
            dt_ms=1.0,
        )
        output = network(encoded, learn=True)
        sample_spikes = float(output["Ae"].sum().item())
        total_spikes += sample_spikes
        examples += 1
        network.reset_state()
        progress.set_postfix(mean_spikes=f"{total_spikes / examples:.1f}")

    return {
        "examples": examples,
        "mean_excitatory_spikes": total_spikes / max(examples, 1),
    }


@contextmanager
def frozen_theta(network: DiehlAndCook2015SJ) -> Iterator[None]:
    """Keep the learned adaptive threshold fixed during readout/evaluation."""
    node = network.exc_neurons
    old_plus, old_tau = node.theta_plus, node.tau_theta
    node.theta_plus, node.tau_theta = 0.0, float("inf")
    try:
        yield
    finally:
        node.theta_plus, node.tau_theta = old_plus, old_tau


@torch.no_grad()
def assign_neuron_labels(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    n_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    description: str,
) -> torch.Tensor:
    """Assign each excitatory neuron to its highest-response class."""
    class_spikes = torch.zeros(n_classes, args.n_neurons, device=device)
    class_examples = torch.zeros(n_classes, device=device)

    with frozen_theta(network):
        for image, label in tqdm(loader, desc=description):
            encoded = poisson_encode(
                image.to(device, non_blocking=True),
                time_steps=args.time_steps,
                max_rate_hz=args.max_rate_hz,
                dt_ms=1.0,
            )
            output = network(encoded, learn=False)
            counts = output["Ae"].sum(dim=(0, 1))
            target = int(label.reshape(-1)[0].item())
            class_spikes[target] += counts
            class_examples[target] += 1
            network.reset_state()

    mean_rates = class_spikes / class_examples.clamp_min(1).unsqueeze(1)
    assignments = mean_rates.argmax(dim=0)
    assignments[mean_rates.sum(dim=0) == 0] = -1
    return assignments


@torch.no_grad()
def evaluate_accuracy(
    network: DiehlAndCook2015SJ,
    loader: DataLoader,
    assignments: torch.Tensor,
    n_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    description: str,
) -> float:
    """Evaluate mean-spike majority-vote accuracy."""
    correct = 0
    total = 0

    with frozen_theta(network):
        for image, label in tqdm(loader, desc=description):
            encoded = poisson_encode(
                image.to(device, non_blocking=True),
                time_steps=args.time_steps,
                max_rate_hz=args.max_rate_hz,
                dt_ms=1.0,
            )
            output = network(encoded, learn=False)
            spike_counts = output["Ae"].sum(dim=(0, 1))
            votes = spike_counts.new_zeros(n_classes)
            for class_id in range(n_classes):
                mask = assignments == class_id
                if mask.any():
                    votes[class_id] = spike_counts[mask].mean()
            prediction = int(votes.argmax().item())
            target = int(label.reshape(-1)[0].item())
            correct += int(prediction == target)
            total += 1
            network.reset_state()

    return correct / max(total, 1)


def evaluate_network(
    network: DiehlAndCook2015SJ,
    assignment_dataset: Dataset,
    test_dataset: Dataset,
    n_classes: int,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    description: str,
) -> float:
    """Build the unsupervised readout and return test accuracy."""
    seed_everything(seed)
    assignment_subset = select_fixed_subset(
        assignment_dataset, args.assign_limit, seed
    )
    test_subset = select_fixed_subset(test_dataset, args.test_limit, seed + 1)
    assignments = assign_neuron_labels(
        network,
        make_loader(assignment_subset, seed + 2, args.num_workers),
        n_classes,
        args,
        device,
        f"{description} assign",
    )
    return evaluate_accuracy(
        network,
        make_loader(test_subset, seed + 3, args.num_workers),
        assignments,
        n_classes,
        args,
        device,
        f"{description} test",
    )


def normalized_input_stress(counts: np.ndarray) -> np.ndarray:
    """Average [neurons, 784] counters and min-max normalize to [0, 1]."""
    input_stress = np.asarray(counts, dtype=np.float64).mean(axis=0)
    low, high = float(input_stress.min()), float(input_stress.max())
    if high > low:
        return (input_stress - low) / (high - low)
    return np.zeros_like(input_stress)


def stress_statistics(counts: np.ndarray) -> dict[str, float | int]:
    flat = np.asarray(counts).reshape(-1)
    return {
        "total_updates": int(flat.sum()),
        "mean_updates": float(flat.mean()),
        "std_updates": float(flat.std()),
        "max_updates": int(flat.max()) if flat.size else 0,
        "updated_synapses": int(np.count_nonzero(flat)),
        "fraction_updated": float(np.count_nonzero(flat) / max(flat.size, 1)),
        "p50": float(np.percentile(flat, 50)),
        "p90": float(np.percentile(flat, 90)),
        "p95": float(np.percentile(flat, 95)),
        "p99": float(np.percentile(flat, 99)),
    }


def save_heatmap_triplet(
    maps: dict[str, np.ndarray], output_path: Path, title: str
) -> None:
    high = max(float(np.max(value)) for value in maps.values())
    norm = Normalize(vmin=0.0, vmax=max(high, 1.0))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)

    last_image = None
    for axis, branch in zip(axes, BRANCHES):
        last_image = axis.imshow(
            maps[branch].reshape(28, 28), cmap="hot", norm=norm,
            interpolation="nearest"
        )
        axis.set_title(branch.replace("_", " ").title())
        axis.set_xlabel("Input column")
        axis.set_ylabel("Input row")

    figure.suptitle(title)
    figure.colorbar(last_image, ax=axes, label="Accumulated significant updates")
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)


def save_histogram_triplet(
    counts: dict[str, np.ndarray], output_path: Path, title: str
) -> None:
    maximum = max(int(np.max(value)) for value in counts.values())
    bins = (
        np.arange(-0.5, maximum + 1.5, 1.0)
        if maximum <= 100
        else np.linspace(0, maximum, 101)
    )
    # Compute every histogram with the same bins before plotting so that both
    # the x-axis and y-axis limits can be identical across all three panels.
    histogram_heights = {
        branch: np.histogram(counts[branch].reshape(-1), bins=bins)[0]
        for branch in BRANCHES
    }
    highest_bin = max(int(heights.max()) for heights in histogram_heights.values())
    y_max = max(1, int(np.ceil(highest_bin * 1.05)))

    figure, axes = plt.subplots(
        1,
        3,
        figsize=(16, 4.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    colors = {"no_remap": "tab:blue", "random": "tab:orange", "spread_stress": "tab:green"}

    for axis, branch in zip(axes, BRANCHES):
        flat = counts[branch].reshape(-1)
        axis.hist(flat, bins=bins, color=colors[branch], edgecolor="black", linewidth=0.25)
        axis.set_title(branch.replace("_", " ").title())
        axis.set_xlabel("Significant-update count")
        axis.set_ylabel("Number of synapses")
        axis.set_xlim(float(bins[0]), float(bins[-1]))
        axis.set_ylim(0, y_max)
        axis.grid(axis="y", alpha=0.25)

    figure.suptitle(title)
    figure.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(figure)


def save_cycle_outputs(
    directory: Path,
    incremental: dict[str, np.ndarray],
    cumulative: dict[str, np.ndarray],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for branch in BRANCHES:
        np.save(directory / f"{branch}_incremental_counts.npy", incremental[branch])
        np.save(directory / f"{branch}_cumulative_counts.npy", cumulative[branch])

    incremental_maps = {name: value.mean(axis=0) for name, value in incremental.items()}
    cumulative_maps = {name: value.mean(axis=0) for name, value in cumulative.items()}
    save_heatmap_triplet(
        incremental_maps,
        directory / "incremental_stress_heatmaps.png",
        "Incremental stress from this retraining cycle",
    )
    save_heatmap_triplet(
        cumulative_maps,
        directory / "cumulative_stress_heatmaps.png",
        "Cumulative physical stress through this cycle",
    )
    save_histogram_triplet(
        incremental,
        directory / "incremental_stress_histograms.png",
        "Incremental significant-update distributions",
    )
    save_histogram_triplet(
        cumulative,
        directory / "cumulative_stress_histograms.png",
        "Cumulative significant-update distributions",
    )


def build_dataset_schedule(
    names: list[str], cycles: int, rng: random.Random
) -> tuple[str, list[str]]:
    """Choose one root and balanced successive targets without replacement.

    Every non-root dataset is used once before a new shuffled block begins.
    The root dataset is not reused as a target within the same physical
    lifetime.
    """
    root_name = rng.choice(names)
    candidates = [name for name in names if name != root_name]
    targets: list[str] = []
    while len(targets) < cycles:
        block = candidates.copy()
        rng.shuffle(block)
        if targets and len(block) > 1 and block[0] == targets[-1]:
            block[0], block[1] = block[1], block[0]
        targets.extend(block)
    return root_name, targets[:cycles]


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    """Rewrite a small results table so completed work survives interruption."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path("remapping_results"))
    parser.add_argument(
        "--cycles",
        "--repetitions",
        dest="cycles",
        type=int,
        default=5,
        help=(
            "Successive reset/remap/retrain cycles after the single root. "
            "--repetitions is retained as a deprecated alias."
        ),
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Independent complete lifetimes; each trial trains a new root",
    )
    parser.add_argument("--train-limit", type=int, default=10_000)
    parser.add_argument("--assign-limit", type=int, default=10_000)
    parser.add_argument("--test-limit", type=int, default=2_000)
    parser.add_argument("--activity-samples", type=int, default=1_000)
    parser.add_argument("--n-neurons", type=int, default=100)
    parser.add_argument("--time-steps", type=int, default=350)
    parser.add_argument("--max-rate-hz", type=float, default=128.0)
    parser.add_argument("--nu-pre", type=float, default=1e-4)
    parser.add_argument("--nu-post", type=float, default=1e-2)
    parser.add_argument("--norm", type=float, default=78.4)
    parser.add_argument("--theta-plus", type=float, default=0.05)
    parser.add_argument("--significant-update-threshold", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
    "--epochs",
    type=int,
    default=1,
    help="Number of training epochs for the root and each retraining cycle",
)
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Use 1 trial, 2 cycles, and 500 examples per training/evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick_test:
        args.trials = 1
        args.cycles = 2
        args.train_limit = 500
        args.assign_limit = 500
        args.test_limit = 500
        args.activity_samples = 500

    if args.cycles <= 0:
        raise ValueError("--cycles must be positive")
    if args.trials <= 0:
        raise ValueError("--trials must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = choose_device(args.device)
    pool = load_dataset_pool(args.data_dir)
    names = list(pool)
    log_rows: list[dict] = []
    accuracy_rows: list[dict] = []
    final_summary: dict[str, dict] = {}

    configuration = vars(args).copy()
    configuration["data_dir"] = str(args.data_dir)
    configuration["output_dir"] = str(args.output_dir)
    configuration["device_used"] = str(device)
    configuration["available_datasets"] = names
    with (args.output_dir / "configuration.json").open("w", encoding="utf-8") as handle:
        json.dump(configuration, handle, indent=2)

    print(f"Device: {device}")
    print(
        f"Trials: {args.trials}; successive cycles/trial: {args.cycles}; "
        f"examples/training: {args.train_limit}"
    )

    for trial in range(1, args.trials + 1):
        trial_seed = args.seed + trial * 1_000_000
        trial_rng = random.Random(trial_seed)
        root_name, target_names = build_dataset_schedule(
            names, args.cycles, trial_rng
        )
        trial_dir = args.output_dir / f"trial_{trial:03d}_{root_name}_root"
        trial_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Trial {trial}: root={root_name} ===")
        print("Target sequence:", " -> ".join(target_names))

        # The root is trained exactly once in this complete lifetime.
        root_pair = pool[root_name]
        effective_root_limit = min(args.train_limit, len(root_pair.train))
        print(
            f"Root training length: {effective_root_limit} "
            f"(available={len(root_pair.train)})"
        )
        root_subset = select_fixed_subset(
            root_pair.train, effective_root_limit, trial_seed + 1
        )
        seed_everything(trial_seed + 2)
        root_network = make_network(args, device)
        seed_everything(trial_seed + 3)
        root_metrics = train_one_epoch(
            root_network,
            make_loader(root_subset, trial_seed + 3, args.num_workers),
            args,
            device,
            f"Trial {trial} root ({root_name})",
        )
        root_counts = root_network.significant_update_counts.detach().cpu().numpy().astype(np.int64)
        root_accuracy = evaluate_network(
            root_network,
            root_pair.train,
            root_pair.test,
            root_pair.n_classes,
            args,
            device,
            trial_seed + 100,
            f"Trial {trial} root ({root_name})",
        )
        print(f"Root test accuracy: {root_accuracy:.4f}")

        np.save(trial_dir / "root_stress_counts.npy", root_counts)
        accuracy_rows.append({
            "trial": trial,
            "stage": "root",
            "cycle": 0,
            "dataset": root_name,
            "method": "root",
            "test_accuracy": root_accuracy,
        })
        write_csv_rows(args.output_dir / "test_accuracies.csv", accuracy_rows)
        del root_network
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # The three methods begin with identical physical wear from the root.
        cumulative = {branch: root_counts.copy() for branch in BRANCHES}
        total_incremental = {
            branch: np.zeros_like(root_counts) for branch in BRANCHES
        }

        for cycle, target_name in enumerate(target_names, start=1):
            cycle_seed = trial_seed + cycle * 10_000
            subset_seed = cycle_seed + 1
            loader_seed = cycle_seed + 2
            model_seed = cycle_seed + 3
            mapping_seed = cycle_seed + 4
            target_pair = pool[target_name]
            effective_train_limit = min(args.train_limit, len(target_pair.train))
            target_subset = select_fixed_subset(
                target_pair.train, effective_train_limit, subset_seed
            )
            activity_samples = min(args.activity_samples, len(target_subset))
            cycle_dir = trial_dir / f"cycle_{cycle:03d}_{target_name}"
            print(
                f"\n--- Trial {trial}, cycle {cycle}/{args.cycles}: "
                f"reset/remap/retrain on {target_name} "
                f"({effective_train_limit} examples) ---"
            )

            # One common logical reset state for all three strategies.
            seed_everything(model_seed)
            fresh_network = make_network(args, device)
            fresh_state = copy.deepcopy(fresh_network.state_dict())
            del fresh_network

            branch_datasets: dict[str, Dataset] = {"no_remap": target_subset}
            branch_datasets["random"] = remap_inputs(
                target_subset, mode="random", seed=mapping_seed
            )
            branch_datasets["spread_stress"] = remap_inputs(
                target_subset,
                mode="spread_stress",
                stress_values=normalized_input_stress(
                    cumulative["spread_stress"]
                ),
                n_samples=activity_samples,
                seed=mapping_seed,
            )

            assignment_datasets: dict[str, Dataset] = {
                "no_remap": target_pair.train
            }
            test_datasets: dict[str, Dataset] = {
                "no_remap": target_pair.test
            }
            for branch in ("random", "spread_stress"):
                wrapped = branch_datasets[branch]
                assignment_datasets[branch] = RemappedDataset(
                    target_pair.train,
                    mapping=wrapped.mapping,
                    mode=branch,
                )
                test_datasets[branch] = RemappedDataset(
                    target_pair.test,
                    mapping=wrapped.mapping,
                    mode=branch,
                )

            incremental: dict[str, np.ndarray] = {}
            for branch in BRANCHES:
                seed_everything(model_seed)
                network = make_network(args, device)
                network.load_state_dict(copy.deepcopy(fresh_state))

                # Identical sample order and Poisson draws for all methods.
                seed_everything(loader_seed)
                metrics = train_one_epoch(
                    network,
                    make_loader(
                        branch_datasets[branch], loader_seed, args.num_workers
                    ),
                    args,
                    device,
                    f"Trial {trial} cycle {cycle} {branch} ({target_name})",
                )
                branch_counts = (
                    network.significant_update_counts.detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64)
                )
                branch_accuracy = evaluate_network(
                    network,
                    assignment_datasets[branch],
                    test_datasets[branch],
                    target_pair.n_classes,
                    args,
                    device,
                    cycle_seed + 200,
                    f"Trial {trial} cycle {cycle} {branch} ({target_name})",
                )
                print(f"{branch} test accuracy: {branch_accuracy:.4f}")

                incremental[branch] = branch_counts
                total_incremental[branch] += branch_counts
                cumulative[branch] += branch_counts

                row = {
                    "trial": trial,
                    "cycle": cycle,
                    "root_dataset": root_name,
                    "target_dataset": target_name,
                    "method": branch,
                    "root_examples": root_metrics["examples"],
                    "training_examples": metrics["examples"],
                    "root_mean_spikes": root_metrics["mean_excitatory_spikes"],
                    "training_mean_spikes": metrics["mean_excitatory_spikes"],
                    "root_accuracy": root_accuracy,
                    "test_accuracy": branch_accuracy,
                }
                row.update({
                    f"incremental_{key}": value
                    for key, value in stress_statistics(branch_counts).items()
                })
                row.update({
                    f"cumulative_{key}": value
                    for key, value in stress_statistics(cumulative[branch]).items()
                })
                log_rows.append(row)
                accuracy_rows.append({
                    "trial": trial,
                    "stage": "retraining",
                    "cycle": cycle,
                    "dataset": target_name,
                    "method": branch,
                    "test_accuracy": branch_accuracy,
                })
                write_csv_rows(args.output_dir / "stress_metrics.csv", log_rows)
                write_csv_rows(
                    args.output_dir / "test_accuracies.csv", accuracy_rows
                )
                del network
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            save_cycle_outputs(cycle_dir, incremental, cumulative)

        # Save the actual final physical state of each strategy trajectory.
        for branch in BRANCHES:
            np.save(
                trial_dir / f"final_{branch}_incremental_counts.npy",
                total_incremental[branch],
            )
            np.save(
                trial_dir / f"final_{branch}_cumulative_counts.npy",
                cumulative[branch],
            )

        save_heatmap_triplet(
            {name: value.mean(axis=0) for name, value in cumulative.items()},
            trial_dir / "final_cumulative_stress_heatmaps.png",
            f"Final cumulative physical stress: trial {trial}",
        )
        save_histogram_triplet(
            cumulative,
            trial_dir / "final_cumulative_stress_histograms.png",
            f"Final cumulative stress distributions: trial {trial}",
        )
        final_summary[f"trial_{trial:03d}"] = {
            "root_dataset": root_name,
            "target_sequence": target_names,
            "root": stress_statistics(root_counts),
            "methods": {
                branch: {
                    "incremental": stress_statistics(total_incremental[branch]),
                    "cumulative": stress_statistics(cumulative[branch]),
                }
                for branch in BRANCHES
            },
        }

    write_csv_rows(args.output_dir / "stress_metrics.csv", log_rows)
    write_csv_rows(args.output_dir / "test_accuracies.csv", accuracy_rows)

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(final_summary, handle, indent=2)

    # Dedicated, easy-to-plot table requested for comparing the three methods.
    # Each value is calculated over all physical input synapses at the end of
    # each complete lifetime trial.
    summary_rows = []
    for trial_name, trial_summary in final_summary.items():
        for branch in BRANCHES:
            for stress_type in ("incremental", "cumulative"):
                statistics = trial_summary["methods"][branch][stress_type]
                summary_rows.append({
                    "trial": trial_name,
                    "method": branch,
                    "stress_type": stress_type,
                    "average_significant_updates_per_synapse": statistics[
                        "mean_updates"
                    ],
                    "max_significant_updates_per_synapse": statistics[
                        "max_updates"
                    ],
                })

    summary_csv_path = args.output_dir / "significant_update_summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nFinal lifetime stress summary:")
    print(json.dumps(final_summary, indent=2))
    print(f"Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
