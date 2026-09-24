"""Activity--stress correlation for the locally connected Diehl--Cook SNN."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torchvision import datasets
from torchvision.transforms.functional import to_tensor

from network.local_spikingjelly_diehl_cook import build_local_mask


def configure_plot_style():
    """Compact, colorblind-safe styling suitable for paper figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "legend.fontsize": 11,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="Directory created by train_test_stress_local")
    p.add_argument("--data-dir", type=Path, default=Path("datasets"))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-samples", type=int, default=10)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--sample-step", type=int, default=10)
    return p.parse_args()


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def prepare_local_image(image, size):
    """Match the training script's ToTensor and CenterCrop preprocessing."""
    image = to_tensor(image) if not isinstance(image, torch.Tensor) else image.detach().clone()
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
    if image.shape[-2] < size or image.shape[-1] < size:
        image = F.interpolate(
            image.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
        ).squeeze(0)
    else:
        top, left = (image.shape[-2] - size) // 2, (image.shape[-1] - size) // 2
        image = image[:, top:top + size, left:left + size]
    return image.clamp(0, 1)


def local_mask(args):
    mask, _, _ = build_local_mask(
        (args.input_size, args.input_size), args.kernel_size, args.stride, args.n_filters
    )
    return mask.numpy()


def main():
    args = arguments()
    with (args.run_dir / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    args.input_size = int(config["crop_size"])
    args.kernel_size = int(config["kernel_size"])
    args.stride = int(config["stride"])
    args.n_filters = int(config["n_filters"])
    dataset_name = config["dataset"]
    if dataset_name not in ("mnist", "fashion_mnist", "kmnist", "emnist_letters"):
        raise ValueError(f"Unsupported dataset in run configuration: {dataset_name}")
    if args.output_dir is None:
        args.output_dir = args.run_dir / "stress_estimation"
    configure_plot_style()
    values = (args.input_size, args.kernel_size, args.stride, args.n_filters)
    if min(values) <= 0 or args.kernel_size > args.input_size:
        raise ValueError("Invalid local architecture parameters")
    sizes = list(range(args.min_samples, args.max_samples + 1, args.sample_step))
    if not sizes or any(n <= 0 or n % 10 for n in sizes):
        raise ValueError("All tested sample sizes must be positive multiples of 10")

    path = args.run_dir / "cumulative_significant_updates.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Stress file not found: {path.resolve()}")
    counts = np.load(path, allow_pickle=False)
    mask = local_mask(args)
    if counts.shape != mask.shape:
        raise ValueError(
            f"Stress shape {counts.shape} != local-network shape {mask.shape}. "
            "Use the training run's input size, kernel, stride and filter count."
        )
    if np.any(counts < 0) or np.any(counts[~mask]):
        raise ValueError("Stress counts must be nonnegative and zero outside physical synapses")

    # Mean count per physical synapse driven by each input pixel.
    fanout = mask.sum(0)
    connected = fanout > 0
    stress = (counts.astype(np.float64) * mask).sum(0)
    stress[connected] /= fanout[connected]
    stress[~connected] = 0

    dataset_class = {
        "mnist": datasets.MNIST,
        "fashion_mnist": datasets.FashionMNIST,
        "kmnist": datasets.KMNIST,
        "emnist_letters": datasets.EMNIST,
    }[dataset_name]
    kwargs = {"split": "letters"} if dataset_name == "emnist_letters" else {}
    dataset = dataset_class(root=args.data_dir, train=True, download=True, **kwargs)
    generator = torch.Generator().manual_seed(args.seed)
    indices = {}
    for class_id in range(10):
        target_id = class_id + (1 if dataset_name == "emnist_letters" else 0)
        candidates = torch.where(dataset.targets == target_id)[0]
        if len(candidates) < args.max_samples // 10:
            raise ValueError(f"Class {target_id} has too few examples")
        indices[class_id] = candidates[
            torch.randperm(len(candidates), generator=generator)[:args.max_samples // 10]
        ]

    rows, final_activity = [], None
    for n_samples in sizes:
        per_class = n_samples // 10
        images = [
            prepare_local_image(dataset[int(index)][0], args.input_size)
            for class_id in range(10)
            for index in indices[class_id][:per_class]
        ]
        activity = torch.stack(images).mean(0).squeeze(0).numpy().astype(np.float64)
        pearson = pearsonr(activity.reshape(-1)[connected], stress[connected])
        spearman = spearmanr(activity.reshape(-1)[connected], stress[connected])
        row = {
            "sample_size": n_samples,
            "samples_per_class": per_class,
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_rho": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
        }
        rows.append(row)
        final_activity = activity
        print(
            f"N={n_samples:3d} ({per_class:2d}/class) | "
            f"Pearson r={row['pearson_r']:+.5f}, p={row['pearson_p']:.3e} | "
            f"Spearman rho={row['spearman_rho']:+.5f}, p={row['spearman_p']:.3e}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f"{dataset_name}_local_update_correlations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    stress_map = stress.reshape(args.input_size, args.input_size)
    np.save(args.output_dir / "average_connected_stress_per_input.npy", stress_map)
    np.save(args.output_dir / f"{dataset_name}_average_pixel_activity.npy", final_activity)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    im = axes[0].imshow(
        normalize(final_activity), cmap="hot", vmin=0, vmax=1,
        interpolation="nearest",
    )
    axes[0].set_title(f"{dataset_name} pixel activity\n{sizes[-1]} images — {sizes[-1] // 10} per class")
    axes[0].set_xlabel("Pixel column")
    axes[0].set_ylabel("Pixel row")
    colorbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    colorbar.set_label("Normalized average pixel activity")
    im = axes[1].imshow(
        normalize(stress_map), cmap="hot", vmin=0, vmax=1,
        interpolation="nearest",
    )
    axes[1].set_title("Significant Synaptic Updates\nMean over connected synapses")
    axes[1].set_xlabel("Input-unit column")
    axes[1].set_ylabel("Input-unit row")
    colorbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    colorbar.set_label("Normalized average update count")
    heatmap_base = args.output_dir / "pixel_activity_vs_local_stress_heatmaps"
    fig.savefig(heatmap_base.with_suffix(".png"))
    fig.savefig(heatmap_base.with_suffix(".pdf"))
    plt.close(fig)

    x = [r["sample_size"] for r in rows]
    py = [r["pearson_r"] for r in rows]
    sy = [r["spearman_rho"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5.8), constrained_layout=True)
    ax.plot(
        x, py, color="#315A9E", marker="o", markersize=6,
        markerfacecolor="white", markeredgewidth=1.5,
        label="Pearson correlation",
    )
    ax.plot(
        x, sy, color="#C84F52", marker="s", markersize=5.8,
        markerfacecolor="white", markeredgewidth=1.5,
        linestyle="--", label="Spearman correlation",
    )
    correlations = np.asarray(py + sy)
    padding = max(float(np.ptp(correlations)) * 0.1, 0.02)
    ax.set_ylim(
        max(-1, float(correlations.min()) - padding),
        min(1, float(correlations.max()) + padding),
    )
    ax.set_xticks(x)
    ax.set_xlabel(f"Number of balanced {dataset_name} samples")
    ax.set_ylabel("Correlation coefficient")
    ax.set_title("Pixel activity–significant update correlation")
    ax.grid(True, color="0.85", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right")
    correlation_base = args.output_dir / "correlation_vs_sample_size"
    fig.savefig(correlation_base.with_suffix(".png"))
    fig.savefig(correlation_base.with_suffix(".pdf"))
    plt.close(fig)

    print(f"Connected pixels: {connected.sum()}/{mask.shape[1]}")
    print(f"Results saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
