"""Cumulative input-remapping stress experiment for the local Diehl--Cook SNN.

The experiment trains one root, then compares no remapping, a fixed random
permutation, and stress-aware remapping over successive reset/retrain cycles.
Images are center-cropped to the local model's input size and stress statistics
include only physically present (masked) synapses.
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
import torch.nn.functional as F
from matplotlib.colors import Normalize
from medmnist import OCTMNIST, TissueMNIST
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from network.local_spikingjelly_diehl_cook import LocalDiehlAndCookSJ, poisson_encode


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


def prepare_local_image(image, input_size: int) -> torch.Tensor:
    """Return a normalized grayscale [1,input_size,input_size] center crop."""
    if not isinstance(image, torch.Tensor):
        image = to_tensor(image)
    else:
        image = image.detach().clone()
        if not torch.is_floating_point(image):
            image = image.float()
            if image.numel() and image.max() > 1:
                image.div_(255.0)
        else:
            image = image.float()
    if image.ndim == 2:
        image = image.unsqueeze(0)
    if image.ndim != 3:
        raise ValueError(f"Expected a 2-D or 3-D image, got {tuple(image.shape)}")
    if image.shape[0] not in (1, 2, 3, 4) and image.shape[-1] in (1, 2, 3, 4):
        image = image.permute(2, 0, 1)
    if image.shape[0] == 2:
        image = image.mean(0, keepdim=True)
    elif image.shape[0] >= 3:
        image = 0.2989 * image[0:1] + 0.5870 * image[1:2] + 0.1140 * image[2:3]
    if image.shape[-2] < input_size or image.shape[-1] < input_size:
        image = F.interpolate(
            image.unsqueeze(0), size=(input_size, input_size),
            mode="bilinear", align_corners=False,
        ).squeeze(0)
    else:
        top = (image.shape[-2] - input_size) // 2
        left = (image.shape[-1] - input_size) // 2
        image = image[:, top:top + input_size, left:left + input_size]
    return image.clamp(0.0, 1.0)


class PreparedLocalDataset(Dataset):
    def __init__(self, dataset: Dataset, input_size: int):
        self.dataset, self.input_size = dataset, input_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if isinstance(sample, tuple):
            return (prepare_local_image(sample[0], self.input_size), *sample[1:])
        if isinstance(sample, list):
            return [prepare_local_image(sample[0], self.input_size), *sample[1:]]
        return prepare_local_image(sample, self.input_size)


class RemappedLocalDataset(Dataset):
    """Apply one fixed permutation after images have been prepared/cropped."""
    def __init__(self, dataset: Dataset, mapping, input_size: int, mode: str):
        self.dataset, self.input_size, self.mode = dataset, input_size, mode
        self.mapping = torch.as_tensor(mapping, dtype=torch.long)
        n_input = input_size * input_size
        if self.mapping.shape != (n_input,):
            raise ValueError(f"Expected mapping shape ({n_input},), got {tuple(self.mapping.shape)}")
        if not torch.equal(torch.sort(self.mapping).values, torch.arange(n_input)):
            raise ValueError("mapping must be a complete input-pixel permutation")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if isinstance(sample, (tuple, list)):
            image, rest = sample[0], sample[1:]
            remapped = image.reshape(-1)[self.mapping].reshape(1, self.input_size, self.input_size)
            return (remapped, *rest) if isinstance(sample, tuple) else [remapped, *rest]
        return sample.reshape(-1)[self.mapping].reshape(1, self.input_size, self.input_size)


def estimate_activity(dataset: Dataset, n_samples: int, seed: int) -> np.ndarray:
    n_samples = min(n_samples, len(dataset))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n_samples]
    total = None
    for index in indices:
        sample = dataset[int(index)]
        image = sample[0] if isinstance(sample, (tuple, list)) else sample
        flat = image.reshape(-1).double()
        total = flat.clone() if total is None else total + flat
    values = (total / max(n_samples, 1)).numpy()
    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def make_mapping(dataset: Dataset, mode: str, n_input: int, seed: int,
                 stress=None, activity_samples: int = 1000) -> np.ndarray:
    if mode == "random":
        return torch.randperm(n_input, generator=torch.Generator().manual_seed(seed)).numpy()
    if mode != "spread_stress":
        raise ValueError(f"Unknown remapping mode: {mode}")
    activity = estimate_activity(dataset, activity_samples, seed)
    stress = np.asarray(stress, dtype=np.float64).reshape(-1)
    if activity.shape != (n_input,) or stress.shape != (n_input,):
        raise ValueError("activity and stress must contain one value per local input")
    mapping = np.empty(n_input, dtype=np.int64)
    mapping[np.argsort(stress, kind="stable")] = np.argsort(-activity, kind="stable")
    return mapping


def dataset_specs() -> list[DatasetSpec]:
    return [
        DatasetSpec("mnist", lambda r: datasets.MNIST(r, train=True, download=True), lambda r: datasets.MNIST(r, train=False, download=True), 10),
        DatasetSpec("fashion_mnist", lambda r: datasets.FashionMNIST(r, train=True, download=True), lambda r: datasets.FashionMNIST(r, train=False, download=True), 10),
        DatasetSpec("kmnist", lambda r: datasets.KMNIST(r, train=True, download=True), lambda r: datasets.KMNIST(r, train=False, download=True), 10),
        DatasetSpec("emnist_letters", lambda r: datasets.EMNIST(r, split="letters", train=True, download=True, target_transform=lambda y: y - 1), lambda r: datasets.EMNIST(r, split="letters", train=False, download=True, target_transform=lambda y: y - 1), 26),
        DatasetSpec("tissue_mnist", lambda r: TissueMNIST(root=str(r / "MedMNIST"), split="train", download=True), lambda r: TissueMNIST(root=str(r / "MedMNIST"), split="test", download=True), 8),
        DatasetSpec("oct_mnist", lambda r: OCTMNIST(root=str(r / "MedMNIST"), split="train", download=True), lambda r: OCTMNIST(root=str(r / "MedMNIST"), split="test", download=True), 4),
    ]


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    return torch.device(name)


def load_dataset_pool(data_dir: Path, input_size: int) -> dict[str, DatasetPair]:
    pool, failures = {}, {}
    for spec in dataset_specs():
        try:
            print(f"Loading dataset: {spec.name}")
            pool[spec.name] = DatasetPair(
                PreparedLocalDataset(spec.train_factory(data_dir), input_size),
                PreparedLocalDataset(spec.test_factory(data_dir), input_size), spec.n_classes)
        except Exception as error:
            failures[spec.name] = f"{type(error).__name__}: {error}"
            print(f"Skipping {spec.name}: {failures[spec.name]}")
    if len(pool) < 2:
        raise RuntimeError(f"At least two datasets are required. Failures: {failures}")
    print("Available datasets:", ", ".join(pool))
    return pool


def select_subset(dataset: Dataset, limit: int, seed: int) -> Subset:
    count = len(dataset) if limit <= 0 else min(limit, len(dataset))
    ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count].tolist()
    return Subset(dataset, ids)


def make_loader(dataset: Dataset, seed: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=1, shuffle=True,
                      generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, pin_memory=torch.cuda.is_available())


def make_network(args, device):
    return LocalDiehlAndCookSJ(
        input_shape=(args.input_size, args.input_size), kernel_size=args.kernel_size,
        stride=args.stride, n_filters=args.n_filters,
        nu=(args.nu_pre, args.nu_post), norm=args.norm,
        theta_plus=args.theta_plus,
        significant_update_threshold=args.significant_update_threshold,
    ).to(device)


@torch.no_grad()
def train_epoch(network, loader, args, device, description):
    spikes = examples = 0
    progress = tqdm(loader, desc=description)
    for batch in progress:
        image = batch[0] if isinstance(batch, (tuple, list)) else batch
        output = network(poisson_encode(image.to(device), args.time_steps, args.max_rate_hz), learn=True)
        spikes += float(output["Ae"].sum()); examples += 1; network.reset_state()
        progress.set_postfix(mean_spikes=f"{spikes/examples:.1f}")
    return {"examples": examples, "mean_excitatory_spikes": spikes / max(examples, 1)}


@contextmanager
def frozen_theta(network) -> Iterator[None]:
    node = network.exc_neurons
    old_plus, old_tau = node.theta_plus, node.tau_theta
    node.theta_plus, node.tau_theta = 0.0, float("inf")
    try: yield
    finally: node.theta_plus, node.tau_theta = old_plus, old_tau


@torch.no_grad()
def assign_labels(network, loader, n_classes, args, device, description):
    class_spikes = torch.zeros(n_classes, network.n_neurons, device=device)
    class_examples = torch.zeros(n_classes, device=device)
    with frozen_theta(network):
        for image, label in tqdm(loader, desc=description):
            counts = network(poisson_encode(image.to(device), args.time_steps, args.max_rate_hz), learn=False)["Ae"].sum((0, 1))
            target = int(label.reshape(-1)[0]); class_spikes[target] += counts; class_examples[target] += 1
            network.reset_state()
    rates = class_spikes / class_examples.clamp_min(1).unsqueeze(1)
    assignments = rates.argmax(0); assignments[rates.sum(0) == 0] = -1
    return assignments


@torch.no_grad()
def test_accuracy(network, loader, assignments, n_classes, args, device, description):
    correct = total = 0
    with frozen_theta(network):
        for image, label in tqdm(loader, desc=description):
            counts = network(poisson_encode(image.to(device), args.time_steps, args.max_rate_hz), learn=False)["Ae"].sum((0, 1))
            votes = counts.new_zeros(n_classes)
            for class_id in range(n_classes):
                selected = assignments == class_id
                if selected.any(): votes[class_id] = counts[selected].mean()
            correct += int(int(votes.argmax()) == int(label.reshape(-1)[0])); total += 1
            network.reset_state()
    return correct / max(total, 1)


def evaluate(network, train_dataset, test_dataset, n_classes, args, device, seed, description):
    seed_everything(seed)
    assignments = assign_labels(network, make_loader(select_subset(train_dataset, args.assign_limit, seed), seed + 2, args.num_workers), n_classes, args, device, description + " assign")
    return test_accuracy(network, make_loader(select_subset(test_dataset, args.test_limit, seed + 1), seed + 3, args.num_workers), assignments, n_classes, args, device, description + " test")


def connected_input_stress(counts: np.ndarray, mask: np.ndarray) -> np.ndarray:
    totals = (counts * mask).sum(0, dtype=np.float64)
    fanout = mask.sum(0).clip(min=1)
    values = totals / fanout
    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def stress_stats(counts: np.ndarray, mask: np.ndarray) -> dict:
    flat = np.asarray(counts)[mask]
    return {"total_updates": int(flat.sum()), "mean_updates": float(flat.mean()),
            "std_updates": float(flat.std()), "max_updates": int(flat.max()) if flat.size else 0,
            "updated_synapses": int(np.count_nonzero(flat)),
            "fraction_updated": float(np.count_nonzero(flat) / max(flat.size, 1)),
            **{f"p{p}": float(np.percentile(flat, p)) for p in (50, 90, 95, 99)}}


def input_map(counts: np.ndarray, mask: np.ndarray, size: int) -> np.ndarray:
    return ((counts * mask).sum(0) / mask.sum(0).clip(min=1)).reshape(size, size)


def save_plots(directory: Path, incremental, cumulative, mask, size):
    directory.mkdir(parents=True, exist_ok=True)
    for branch in BRANCHES:
        np.save(directory / f"{branch}_incremental_counts.npy", incremental[branch])
        np.save(directory / f"{branch}_cumulative_counts.npy", cumulative[branch])
    for kind, values in (("incremental", incremental), ("cumulative", cumulative)):
        maps = {b: input_map(values[b], mask, size) for b in BRANCHES}
        high = max(float(v.max()) for v in maps.values())
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        for ax, branch in zip(axes, BRANCHES):
            im = ax.imshow(maps[branch], cmap="hot", norm=Normalize(0, max(high, 1)))
            ax.set_title(branch.replace("_", " ").title())
        fig.colorbar(im, ax=axes, label="Mean significant updates per connected synapse")
        fig.savefig(directory / f"{kind}_stress_heatmaps.png", dpi=250); plt.close(fig)
        connected = {b: values[b][mask] for b in BRANCHES}
        maximum = max(int(v.max()) for v in connected.values())
        bins = np.arange(-.5, maximum + 1.5) if maximum <= 100 else np.linspace(0, maximum, 101)
        heights = {b: np.histogram(connected[b], bins=bins)[0] for b in BRANCHES}
        ymax = max(1, int(np.ceil(max(h.max() for h in heights.values()) * 1.05)))
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True, sharey=True, constrained_layout=True)
        colors = dict(no_remap="tab:blue", random="tab:orange", spread_stress="tab:green")
        for ax, branch in zip(axes, BRANCHES):
            ax.hist(connected[branch], bins=bins, color=colors[branch], edgecolor="black", linewidth=.25)
            ax.set_title(branch.replace("_", " ").title()); ax.set_ylim(0, ymax); ax.grid(axis="y", alpha=.25)
        fig.savefig(directory / f"{kind}_stress_histograms.png", dpi=250); plt.close(fig)


def schedule(names, cycles, rng):
    root = rng.choice(names); choices = [x for x in names if x != root]; targets = []
    while len(targets) < cycles:
        block = choices.copy(); rng.shuffle(block); targets.extend(block)
    return root, targets[:cycles]


def write_csv(path: Path, rows: list[dict]):
    if not rows: return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("datasets")); p.add_argument("--output-dir", type=Path, default=Path("local_remapping_results"))
    p.add_argument("--cycles", type=int, default=5); p.add_argument("--trials", type=int, default=1); p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--train-limit", type=int, default=60_000); p.add_argument("--assign-limit", type=int, default=10_000); p.add_argument("--test-limit", type=int, default=10_000); p.add_argument("--activity-samples", type=int, default=1000)
    p.add_argument("--input-size", type=int, default=20); p.add_argument("--kernel-size", type=int, default=12); p.add_argument("--stride", type=int, default=4); p.add_argument("--n-filters", type=int, default=50)
    p.add_argument("--time-steps", type=int, default=250); p.add_argument("--max-rate-hz", type=float, default=60.0)
    p.add_argument("--nu-pre", type=float, default=1e-4); p.add_argument("--nu-post", type=float, default=1e-2); p.add_argument("--norm", type=float, default=None); p.add_argument("--theta-plus", type=float, default=.05); p.add_argument("--significant-update-threshold", type=float, default=.01)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--num-workers", type=int, default=0); p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto"); p.add_argument("--quick-test", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick_test:
        args.cycles = 2; args.trials = 1; args.train_limit = args.assign_limit = args.test_limit = args.activity_samples = 500
    if min(args.cycles, args.trials, args.epochs) <= 0: raise ValueError("cycles, trials, and epochs must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True); seed_everything(args.seed); device = choose_device(args.device)
    pool = load_dataset_pool(args.data_dir, args.input_size); names = list(pool); rows = []; accuracies = []; summaries = {}
    config = vars(args).copy(); config.update(data_dir=str(args.data_dir), output_dir=str(args.output_dir), device_used=str(device), available_datasets=names)
    with (args.output_dir / "configuration.json").open("w") as f: json.dump(config, f, indent=2)
    probe = make_network(args, device); mask = probe.connection_mask.detach().cpu().numpy().astype(bool); n_neurons = probe.n_neurons; n_physical = probe.n_physical_synapses; del probe
    print(f"Local network: {n_neurons} neurons, {n_physical} physical plastic synapses")
    for trial in range(1, args.trials + 1):
        base_seed = args.seed + trial * 1_000_000; root_name, targets = schedule(names, args.cycles, random.Random(base_seed)); trial_dir = args.output_dir / f"trial_{trial:03d}_{root_name}_root"; trial_dir.mkdir(parents=True, exist_ok=True)
        root_pair = pool[root_name]; root_subset = select_subset(root_pair.train, args.train_limit, base_seed + 1); seed_everything(base_seed + 2); root_net = make_network(args, device)
        for epoch in range(args.epochs): root_metrics = train_epoch(root_net, make_loader(root_subset, base_seed + 3 + epoch, args.num_workers), args, device, f"Trial {trial} root {root_name} epoch {epoch+1}")
        root_counts = root_net.significant_update_counts.cpu().numpy().astype(np.int64); root_acc = evaluate(root_net, root_pair.train, root_pair.test, root_pair.n_classes, args, device, base_seed + 100, f"Trial {trial} root")
        np.save(trial_dir / "root_stress_counts.npy", root_counts); accuracies.append(dict(trial=trial, stage="root", cycle=0, dataset=root_name, method="root", test_accuracy=root_acc)); write_csv(args.output_dir / "test_accuracies.csv", accuracies); del root_net
        cumulative = {b: root_counts.copy() for b in BRANCHES}; total_incremental = {b: np.zeros_like(root_counts) for b in BRANCHES}
        for cycle, target_name in enumerate(targets, 1):
            cycle_seed = base_seed + cycle * 10_000; pair = pool[target_name]; target_subset = select_subset(pair.train, args.train_limit, cycle_seed + 1)
            seed_everything(cycle_seed + 3); fresh = make_network(args, device); fresh.reset_significant_update_counts(); fresh_state = copy.deepcopy(fresh.state_dict()); del fresh
            random_map = make_mapping(target_subset, "random", args.input_size**2, cycle_seed + 4)
            stress_map = make_mapping(target_subset, "spread_stress", args.input_size**2, cycle_seed + 4, connected_input_stress(cumulative["spread_stress"], mask), args.activity_samples)
            maps = {"random": random_map, "spread_stress": stress_map}
            train_sets = {"no_remap": target_subset, **{b: RemappedLocalDataset(target_subset, maps[b], args.input_size, b) for b in maps}}
            assign_sets = {"no_remap": pair.train, **{b: RemappedLocalDataset(pair.train, maps[b], args.input_size, b) for b in maps}}
            test_sets = {"no_remap": pair.test, **{b: RemappedLocalDataset(pair.test, maps[b], args.input_size, b) for b in maps}}
            incremental = {}
            for branch in BRANCHES:
                seed_everything(cycle_seed + 3); net = make_network(args, device); net.load_state_dict(copy.deepcopy(fresh_state))
                for epoch in range(args.epochs): metrics = train_epoch(net, make_loader(train_sets[branch], cycle_seed + 2 + epoch, args.num_workers), args, device, f"T{trial} C{cycle} {branch} {target_name} E{epoch+1}")
                counts = net.significant_update_counts.cpu().numpy().astype(np.int64); incremental[branch] = counts; total_incremental[branch] += counts; cumulative[branch] += counts
                acc = evaluate(net, assign_sets[branch], test_sets[branch], pair.n_classes, args, device, cycle_seed + 200, f"T{trial} C{cycle} {branch}")
                row = dict(trial=trial, cycle=cycle, root_dataset=root_name, target_dataset=target_name, method=branch, training_examples=metrics["examples"] * args.epochs, training_mean_spikes=metrics["mean_excitatory_spikes"], root_accuracy=root_acc, test_accuracy=acc)
                row.update({f"incremental_{k}": v for k, v in stress_stats(counts, mask).items()}); row.update({f"cumulative_{k}": v for k, v in stress_stats(cumulative[branch], mask).items()}); rows.append(row)
                accuracies.append(dict(trial=trial, stage="retraining", cycle=cycle, dataset=target_name, method=branch, test_accuracy=acc)); write_csv(args.output_dir / "stress_metrics.csv", rows); write_csv(args.output_dir / "test_accuracies.csv", accuracies); del net
            save_plots(trial_dir / f"cycle_{cycle:03d}_{target_name}", incremental, cumulative, mask, args.input_size)
        for branch in BRANCHES:
            np.save(trial_dir / f"final_{branch}_incremental_counts.npy", total_incremental[branch]); np.save(trial_dir / f"final_{branch}_cumulative_counts.npy", cumulative[branch])
        summaries[f"trial_{trial:03d}"] = {"root_dataset": root_name, "target_sequence": targets, "root": stress_stats(root_counts, mask), "methods": {b: {"incremental": stress_stats(total_incremental[b], mask), "cumulative": stress_stats(cumulative[b], mask)} for b in BRANCHES}}
    write_csv(args.output_dir / "stress_metrics.csv", rows); write_csv(args.output_dir / "test_accuracies.csv", accuracies)
    with (args.output_dir / "summary.json").open("w") as f: json.dump(summaries, f, indent=2)
    summary_rows = [{"trial": t, "method": b, "stress_type": kind, "average_significant_updates_per_synapse": data["methods"][b][kind]["mean_updates"], "max_significant_updates_per_synapse": data["methods"][b][kind]["max_updates"]} for t, data in summaries.items() for b in BRANCHES for kind in ("incremental", "cumulative")]
    write_csv(args.output_dir / "significant_update_summary.csv", summary_rows)
    print(json.dumps(summaries, indent=2)); print(f"Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
