"""
Evaluate a trained ON/OFF STDP network on N-MNIST.

Procedure:
1. Load the trained network weights.
2. Compute excitatory spike-count representations for 1000 training samples.
3. Assign each excitatory neuron to its preferred digit.
4. Compute representations for the entire test set.
5. Classify test samples using population voting.
6. Save assignments, representations, predictions, and accuracy.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from spikingjelly.datasets.n_mnist import NMNIST

from network.model import ONOFFSTDPNetwork
from data.saccade_nmnist import (
    NMNISTSaccadeToFrames,
    SaccadeNMNIST,
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cpu")

DATASET_ROOT = "./datasets/NMNIST"
CHECKPOINT_PATH = Path("on_off_stdp_nmnist.pth")
RESULTS_PATH = Path("on_off_stdp_nmnist_test_results.pth")

N_EXC = 400
N_CLASSES = 10

BATCH_SIZE = 8
NUM_WORKERS = 0

# Number of training samples used to assign labels to neurons.
N_ASSIGNMENT_SAMPLES = 1000

SEED = 0

# Polarity channels produced by NMNISTSaccadeToFrames:
# channel 0 = OFF
# channel 1 = ON
OFF_CHANNEL = 0
ON_CHANNEL = 1


# ============================================================
# Dataset creation
# ============================================================

def create_data_loaders():
    transform = NMNISTSaccadeToFrames(
        saccade=0,
        saccade_duration_us=105_000,
        dt_us=1_000,
        polarity=None,
    )

    raw_train_set = NMNIST(
        root=DATASET_ROOT,
        train=True,
        data_type="event",
    )

    raw_test_set = NMNIST(
        root=DATASET_ROOT,
        train=False,
        data_type="event",
    )

    train_set = SaccadeNMNIST(
        raw_train_set,
        transform,
    )

    test_set = SaccadeNMNIST(
        raw_test_set,
        transform,
    )

    # Seeded generator makes the selection of the 1000 training
    # samples reproducible.
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
    )

    return train_loader, test_loader


# ============================================================
# Network loading
# ============================================================

def load_network():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # These parameters must match the training configuration.
    net = ONOFFSTDPNetwork(
        n_exc=N_EXC,
        tau_pre=20.0,
        tau_post=20.0,
        exc_inh_weight=12.0,
        inh_exc_weight=0.1,
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    net.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    net.eval()
    net.reset_state()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH}")
    print(
        "Training epochs saved in checkpoint: "
        f"{checkpoint.get('epochs', 'unknown')}"
    )

    return net


# ============================================================
# Batch validation
# ============================================================

def validate_frames(frames):
    if frames.ndim != 5:
        raise ValueError(
            "Expected frames with shape [B, T, C, H, W], "
            f"but received {tuple(frames.shape)}"
        )

    _, _, channels, height, width = frames.shape

    if channels != 2:
        raise ValueError(
            f"Expected 2 polarity channels, got {channels}"
        )

    if (height, width) != (34, 34):
        raise ValueError(
            "Expected spatial dimensions 34x34, "
            f"got {height}x{width}"
        )


# ============================================================
# Representation extraction
# ============================================================

@torch.no_grad()
def extract_batch_representations(net, frames):
    """
    Compute excitatory spike-count representations.

    Parameters
    ----------
    frames:
        Tensor shaped [B, T, 2, 34, 34].

    Returns
    -------
    Tensor shaped [B, N_EXC].

    Each value is the total number of spikes emitted by one
    excitatory neuron during the complete 105 ms saccade.
    """

    frames = frames.to(
        device=DEVICE,
        dtype=torch.float32,
        non_blocking=True,
    )

    validate_frames(frames)

    batch_size, time_steps, _, _, _ = frames.shape

    # Samples inside one batch are processed independently in
    # parallel. Reset the state before starting the batch.
    net.reset_state()

    spike_counts = torch.zeros(
        batch_size,
        N_EXC,
        device=DEVICE,
    )

    for t in range(time_steps):
        x_off = frames[:, t, OFF_CHANNEL].flatten(1)
        x_on = frames[:, t, ON_CHANNEL].flatten(1)

        exc_spikes, _ = net(
            x_on=x_on,
            x_off=x_off,
        )

        spike_counts += exc_spikes

    # Prevent this batch's membrane potentials and delayed
    # inhibition from affecting the next batch.
    net.reset_state()

    return spike_counts


# ============================================================
# Neuron-to-class assignment
# ============================================================

@torch.no_grad()
def assign_neuron_classes(
    net,
    train_loader,
    max_samples,
):
    """
    Assign every excitatory neuron to the digit that produces its
    highest average spike count.

    Returns
    -------
    assignments:
        Integer tensor shaped [N_EXC].

        assignments[i] is the preferred class of neuron i.
        A value of -1 identifies a neuron that never fired.

    class_mean_activity:
        Tensor shaped [N_CLASSES, N_EXC].
    """

    class_activity_sum = torch.zeros(
        N_CLASSES,
        N_EXC,
        device=DEVICE,
    )

    class_sample_count = torch.zeros(
        N_CLASSES,
        device=DEVICE,
    )

    processed_samples = 0

    progress_bar = tqdm(
        total=max_samples,
        desc="Assigning neuron classes",
        unit="sample",
    )

    for frames, labels in train_loader:
        remaining = max_samples - processed_samples

        if remaining <= 0:
            break

        # Only retain enough elements from the final batch to reach
        # exactly max_samples.
        if frames.shape[0] > remaining:
            frames = frames[:remaining]
            labels = labels[:remaining]

        labels = labels.to(
            device=DEVICE,
            dtype=torch.long,
        )

        representations = extract_batch_representations(
            net,
            frames,
        )

        # Add every sample representation to its corresponding class.
        class_activity_sum.index_add_(
            dim=0,
            index=labels,
            source=representations,
        )

        class_sample_count += torch.bincount(
            labels,
            minlength=N_CLASSES,
        ).to(class_sample_count.dtype)

        current_batch_size = labels.shape[0]
        processed_samples += current_batch_size
        progress_bar.update(current_batch_size)

    progress_bar.close()

    if processed_samples == 0:
        raise RuntimeError("No training samples were processed.")

    missing_classes = torch.where(
        class_sample_count == 0
    )[0]

    if len(missing_classes) > 0:
        raise RuntimeError(
            "The assignment subset contains no examples for classes: "
            f"{missing_classes.tolist()}"
        )

    # Average response of each neuron to each digit.
    class_mean_activity = (
        class_activity_sum
        / class_sample_count.unsqueeze(1)
    )

    # Preferred digit of each neuron.
    assignments = class_mean_activity.argmax(dim=0)

    # Neurons that never emitted a spike should not vote.
    dead_neurons = class_activity_sum.sum(dim=0) == 0
    assignments[dead_neurons] = -1

    print(f"\nProcessed training samples: {processed_samples}")

    for class_index in range(N_CLASSES):
        samples = int(class_sample_count[class_index].item())
        neurons = int(
            (assignments == class_index).sum().item()
        )

        print(
            f"Class {class_index}: "
            f"{samples:4d} samples, "
            f"{neurons:3d} assigned neurons"
        )

    print(
        f"Inactive neurons: "
        f"{int(dead_neurons.sum().item())}/{N_EXC}"
    )

    return assignments, class_mean_activity


# ============================================================
# Population voting
# ============================================================

@torch.no_grad()
def classify_representations(
    representations,
    assignments,
):
    """
    Classify representations using assigned-neuron population voting.

    The score for a class is the mean spike count of the neurons
    assigned to that class. Using the mean prevents classes with more
    assigned neurons from receiving an unfair advantage.
    """

    batch_size = representations.shape[0]

    class_scores = torch.full(
        (batch_size, N_CLASSES),
        fill_value=float("-inf"),
        device=representations.device,
    )

    for class_index in range(N_CLASSES):
        neuron_mask = assignments == class_index

        if neuron_mask.any():
            class_scores[:, class_index] = (
                representations[:, neuron_mask].mean(dim=1)
            )

    predictions = class_scores.argmax(dim=1)

    return predictions, class_scores


# ============================================================
# Test-set evaluation
# ============================================================

@torch.no_grad()
def evaluate_test_set(
    net,
    test_loader,
    assignments,
):
    all_representations = []
    all_predictions = []
    all_targets = []
    all_class_scores = []

    correct = 0
    total = 0
    silent_samples = 0

    progress_bar = tqdm(
        test_loader,
        desc="Evaluating test set",
        unit="batch",
    )

    for frames, labels in progress_bar:
        labels = labels.to(
            device=DEVICE,
            dtype=torch.long,
        )

        representations = extract_batch_representations(
            net,
            frames,
        )

        predictions, class_scores = classify_representations(
            representations,
            assignments,
        )

        correct += (predictions == labels).sum().item()
        total += labels.numel()

        silent_samples += (
            representations.sum(dim=1) == 0
        ).sum().item()

        all_representations.append(
            representations.cpu()
        )
        all_predictions.append(
            predictions.cpu()
        )
        all_targets.append(
            labels.cpu()
        )
        all_class_scores.append(
            class_scores.cpu()
        )

        progress_bar.set_postfix(
            accuracy=f"{correct / total:.4f}",
        )

    if total == 0:
        raise RuntimeError("No test samples were processed.")

    representations = torch.cat(
        all_representations,
        dim=0,
    )

    predictions = torch.cat(
        all_predictions,
        dim=0,
    )

    targets = torch.cat(
        all_targets,
        dim=0,
    )

    class_scores = torch.cat(
        all_class_scores,
        dim=0,
    )

    accuracy = correct / total

    print("\nTest results")
    print(f"Samples: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {total - correct}")
    print(f"Silent samples: {silent_samples}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Accuracy: {100.0 * accuracy:.2f}%")

    return {
        "representations": representations,
        "predictions": predictions,
        "targets": targets,
        "class_scores": class_scores,
        "accuracy": accuracy,
        "silent_samples": silent_samples,
    }


# ============================================================
# Main
# ============================================================

def main():
    torch.manual_seed(SEED)

    print(f"Using device: {DEVICE}")

    train_loader, test_loader = create_data_loaders()
    net = load_network()

    assignments, class_mean_activity = assign_neuron_classes(
        net=net,
        train_loader=train_loader,
        max_samples=N_ASSIGNMENT_SAMPLES,
    )

    results = evaluate_test_set(
        net=net,
        test_loader=test_loader,
        assignments=assignments,
    )

    torch.save(
        {
            "neuron_assignments": assignments.cpu(),
            "class_mean_activity": class_mean_activity.cpu(),
            "test_representations": results["representations"],
            "test_predictions": results["predictions"],
            "test_targets": results["targets"],
            "test_class_scores": results["class_scores"],
            "test_accuracy": results["accuracy"],
            "silent_test_samples": results["silent_samples"],
            "assignment_samples": N_ASSIGNMENT_SAMPLES,
            "n_exc": N_EXC,
            "n_classes": N_CLASSES,
            "checkpoint_path": str(CHECKPOINT_PATH),
            "seed": SEED,
        },
        RESULTS_PATH,
    )

    print(f"\nResults saved to: {RESULTS_PATH}")

    net.reset_state()


if __name__ == "__main__":
    main()