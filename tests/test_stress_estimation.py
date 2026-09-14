from pathlib import Path
import csv
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description=(
        "Compare MNIST pixel activity with significant synaptic "
        "update counts."
    )
)

parser.add_argument(
    "--significant-updates-path",
    type=Path,
    default=Path("results/significant_update_counts_epoch_001.npy"),
    help=(
        "Path to the significant-update count NumPy file "
        "(default: results/significant_update_counts_epoch_001.npy)"
    ),
)

args = parser.parse_args()


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

significant_updates_path = args.significant_updates_path

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "datasets"
output_dir = project_dir / "results"
output_dir.mkdir(parents=True, exist_ok=True)

random_seed = 42
sample_sizes = range(10, 201, 10)

correlation_log_path = output_dir / "mnist_update_correlations.csv"
heatmap_path = output_dir / "pixel_activity_vs_updates_heatmaps.png"
correlation_graph_path = output_dir / "correlation_vs_sample_size.png"

# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------

def min_max_normalize(array):
    array = np.asarray(array, dtype=np.float64)

    minimum = array.min()
    maximum = array.max()

    if maximum > minimum:
        return (array - minimum) / (maximum - minimum)

    return np.zeros_like(array)


# ---------------------------------------------------------------------
# Load and average significant-update counts
# ---------------------------------------------------------------------

if not significant_updates_path.is_file():
    raise FileNotFoundError(
        "Significant-update count file not found: "
        f"{significant_updates_path.resolve()}"
    )

significant_updates = np.load(
    significant_updates_path,
    allow_pickle=True,
)

if significant_updates.ndim != 2:
    raise ValueError(
        "Expected update-count data with shape "
        f"[hidden_neurons, input_units], got {significant_updates.shape}"
    )

if significant_updates.shape[1] != 784:
    raise ValueError(
        f"Expected 784 input units, got {significant_updates.shape[1]}"
    )

# Average update count per input unit
average_updates = (
    significant_updates
    .astype(np.float64)
    .mean(axis=0)
)

normalized_updates = min_max_normalize(
    average_updates
).reshape(28, 28)

print("Significant-update array:", significant_updates.shape)
print(
    "Average update range:",
    average_updates.min(),
    "to",
    average_updates.max(),
)


# ---------------------------------------------------------------------
# Load MNIST
# ---------------------------------------------------------------------

mnist_dataset = MNIST(
    root=dataset_dir,
    train=True,
    transform=ToTensor(),
    download=True,
)

generator = torch.Generator().manual_seed(random_seed)

# Store one independently shuffled list of indices for each class.
# The largest experiment needs 20 images per class.
indices_by_class = {}

for class_id in range(10):
    class_indices = torch.where(
        mnist_dataset.targets == class_id
    )[0]

    permutation = torch.randperm(
        len(class_indices),
        generator=generator,
    )

    indices_by_class[class_id] = class_indices[permutation]


# ---------------------------------------------------------------------
# Compute correlations for sample sizes 10, 20, ..., 200
# ---------------------------------------------------------------------

pearson_values = []
spearman_values = []
results = []

final_average_pixel_activity = None

print("\nCorrelation results")
print("-" * 78)

for sample_size in sample_sizes:
    # Since sample sizes are multiples of 10, this gives equal counts
    # for all ten MNIST classes.
    samples_per_class = sample_size // 10

    selected_images = []

    for class_id in range(10):
        selected_indices = indices_by_class[class_id][
            :samples_per_class
        ]

        for index in selected_indices:
            image, _ = mnist_dataset[int(index)]
            selected_images.append(image)

    # Shape: [sample_size, 1, 28, 28]
    selected_images = torch.stack(selected_images)

    # Raw statistical average activity per pixel
    average_pixel_activity = (
        selected_images
        .mean(dim=0)
        .squeeze(0)
        .numpy()
        .astype(np.float64)
    )

    pixel_vector = average_pixel_activity.reshape(-1)
    update_vector = average_updates.reshape(-1)

    pearson_result = pearsonr(pixel_vector, update_vector)
    spearman_result = spearmanr(pixel_vector, update_vector)

    pearson_r = float(pearson_result.statistic)
    pearson_p = float(pearson_result.pvalue)

    spearman_rho = float(spearman_result.statistic)
    spearman_p = float(spearman_result.pvalue)

    pearson_values.append(pearson_r)
    spearman_values.append(spearman_rho)

    results.append({
        "sample_size": sample_size,
        "samples_per_class": samples_per_class,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
    })

    final_average_pixel_activity = average_pixel_activity

    print(
        f"N={sample_size:3d} "
        f"({samples_per_class:2d}/class) | "
        f"Pearson r={pearson_r:+.5f}, p={pearson_p:.3e} | "
        f"Spearman rho={spearman_rho:+.5f}, "
        f"p={spearman_p:.3e}"
    )


# ---------------------------------------------------------------------
# Save correlation log
# ---------------------------------------------------------------------

with correlation_log_path.open("w", newline="") as csv_file:
    fieldnames = [
        "sample_size",
        "samples_per_class",
        "pearson_r",
        "pearson_p",
        "spearman_rho",
        "spearman_p",
    ]

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(results)


# ---------------------------------------------------------------------
# Save final heatmaps using the 200-image estimate
# ---------------------------------------------------------------------

normalized_pixel_activity = min_max_normalize(
    final_average_pixel_activity
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5.5),
    constrained_layout=True,
)

pixel_image = axes[0].imshow(
    normalized_pixel_activity,
    cmap="hot",
    vmin=0,
    vmax=1,
    interpolation="nearest",
)

axes[0].set_title(
    "MNIST Pixel Activity\n"
    "200 images — 20 per class"
)
axes[0].set_xlabel("Pixel column")
axes[0].set_ylabel("Pixel row")

figure.colorbar(
    pixel_image,
    ax=axes[0],
    label="Normalized average pixel activity",
    fraction=0.046,
    pad=0.04,
)

update_image = axes[1].imshow(
    normalized_updates,
    cmap="hot",
    vmin=0,
    vmax=1,
    interpolation="nearest",
)

axes[1].set_title(
    "Significant Synaptic Updates\n"
    "Average over hidden neurons"
)
axes[1].set_xlabel("Input-unit column")
axes[1].set_ylabel("Input-unit row")

figure.colorbar(
    update_image,
    ax=axes[1],
    label="Normalized average update count",
    fraction=0.046,
    pad=0.04,
)

figure.savefig(
    heatmap_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(figure)


# ---------------------------------------------------------------------
# Plot correlation versus statistical sample size
# ---------------------------------------------------------------------

sample_sizes_list = list(sample_sizes)

plt.figure(figsize=(9, 6))

plt.plot(
    sample_sizes_list,
    pearson_values,
    marker="o",
    linewidth=2,
    markersize=5,
    label="Pearson correlation",
)

plt.plot(
    sample_sizes_list,
    spearman_values,
    marker="s",
    linewidth=2,
    markersize=5,
    label="Spearman correlation",
)

all_correlations = np.array(
    pearson_values + spearman_values,
    dtype=float,
)

correlation_min = all_correlations.min()
correlation_max = all_correlations.max()

value_range = correlation_max - correlation_min
padding = value_range * 0.10 if value_range > 0 else 0.05

y_min = max(-1.0, correlation_min - padding)
y_max = min(1.0, correlation_max + padding)

plt.ylim(y_min, y_max)

# Show zero only if it is reasonably close to the observed range
if y_min <= 0 <= y_max:
    plt.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
    )

plt.xticks(sample_sizes_list)
plt.xlabel("Number of balanced MNIST samples")
plt.ylabel("Correlation coefficient")
plt.title(
    "Pixel Activity–Significant Update Correlation\n"
    "as a Function of Statistical Sample Size"
)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    correlation_graph_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()