from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


TARGET_SIZE = (28, 28)
N_INPUTS = 28 * 28


def prepare_image(image, input_size: int = 28) -> torch.Tensor:
    """
    Convert an image to a normalized grayscale tensor of shape [1, S, S].

    Supports PIL images, NumPy arrays, and PyTorch tensors.
    """
    if not isinstance(image, torch.Tensor):
        image = to_tensor(image)
    else:
        image = image.detach().clone()

        if not torch.is_floating_point(image):
            image = image.float()

            if image.numel() > 0 and image.max() > 1:
                image = image / 255.0
        else:
            image = image.float()

    # [H, W] -> [1, H, W]
    if image.ndim == 2:
        image = image.unsqueeze(0)

    if image.ndim != 3:
        raise ValueError(
            f"Expected an image with 2 or 3 dimensions, got {image.shape}"
        )

    # Convert [H, W, C] to [C, H, W] when necessary.
    if image.shape[0] not in (1, 2, 3, 4):
        if image.shape[-1] in (1, 2, 3, 4):
            image = image.permute(2, 0, 1)
        else:
            raise ValueError(
                f"Could not identify the channel dimension: {image.shape}"
            )

    channels = image.shape[0]

    if channels == 1:
        grayscale = image

    elif channels == 2:
        # For example, ON/OFF event channels.
        grayscale = image.mean(dim=0, keepdim=True)

    elif channels >= 3:
        # RGB luminance conversion.
        grayscale = (
            0.2989 * image[0:1]
            + 0.5870 * image[1:2]
            + 0.1140 * image[2:3]
        )

    else:
        raise ValueError(f"Unsupported channel count: {channels}")

    if input_size <= 0:
        raise ValueError("input_size must be positive")
    height, width = grayscale.shape[-2:]
    if height >= input_size and width >= input_size:
        top = (height - input_size) // 2
        left = (width - input_size) // 2
        grayscale = grayscale[:, top:top + input_size, left:left + input_size]
    else:
        grayscale = F.interpolate(
            grayscale.unsqueeze(0),
            size=(input_size, input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    return grayscale.clamp(0.0, 1.0)


def normalize_values(values) -> np.ndarray:
    """Min-max normalize a one-dimensional array to [0, 1]."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)

    minimum = values.min()
    maximum = values.max()

    if maximum > minimum:
        return (values - minimum) / (maximum - minimum)

    return np.zeros_like(values)


def estimate_pixel_activity(
    dataset: Dataset,
    n_samples: int,
    seed: int = 42,
    input_size: int = 28,
) -> np.ndarray:
    """
    Estimate average normalized activity for all input pixels.

    Random samples are selected from the original, unremapped dataset.

    Returns
    -------
    np.ndarray
        Normalized pixel-activity array with shape (784,).
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be greater than zero.")

    if n_samples > len(dataset):
        raise ValueError(
            f"Requested {n_samples} samples, but the dataset only "
            f"contains {len(dataset)} samples."
        )

    generator = torch.Generator().manual_seed(seed)

    selected_indices = torch.randperm(
        len(dataset),
        generator=generator,
    )[:n_samples]

    activity_sum = torch.zeros(
        input_size * input_size,
        dtype=torch.float64,
    )

    for index in selected_indices:
        sample = dataset[int(index)]
        image = sample[0] if isinstance(sample, (tuple, list)) else sample

        image = prepare_image(image, input_size=input_size)
        activity_sum += image.reshape(-1).double()

    average_activity = activity_sum / n_samples

    return normalize_values(average_activity.numpy())


def load_stress_values(stress_values, input_size: int = 28) -> np.ndarray:
    """
    Load and validate a normalized per-input-pixel stress array.

    stress_values may be an array, tensor, list, or path to a .npy file.
    """
    if isinstance(stress_values, (str, Path)):
        stress_values = np.load(stress_values)

    if isinstance(stress_values, torch.Tensor):
        stress_values = stress_values.detach().cpu().numpy()

    stress_values = np.asarray(
        stress_values,
        dtype=np.float64,
    ).reshape(-1)

    n_inputs = input_size * input_size
    if stress_values.shape != (n_inputs,):
        raise ValueError(
            f"Expected {n_inputs} stress values, got {stress_values.shape}."
        )

    if not np.all(np.isfinite(stress_values)):
        raise ValueError(
            "Stress values contain NaN or infinite values."
        )

    if stress_values.min() < 0 or stress_values.max() > 1:
        raise ValueError(
            "Stress values must be normalized to [0, 1]. "
            f"Observed range: [{stress_values.min()}, "
            f"{stress_values.max()}]."
        )

    return stress_values


def create_random_mapping(seed: int = 42, input_size: int = 28) -> np.ndarray:
    """
    Create a reproducible random permutation of the input pixels.
    """
    generator = torch.Generator().manual_seed(seed)

    return torch.randperm(
        input_size * input_size,
        generator=generator,
    ).numpy()


def create_spread_stress_mapping(
    pixel_activity: np.ndarray,
    stress_values: np.ndarray,
    input_size: int = 28,
) -> np.ndarray:
    """
    Map highly active pixels to low-stress destination positions.

    The returned array follows:

        output[destination] = input[mapping[destination]]
    """
    pixel_activity = np.asarray(
        pixel_activity,
        dtype=np.float64,
    ).reshape(-1)

    stress_values = np.asarray(
        stress_values,
        dtype=np.float64,
    ).reshape(-1)

    n_inputs = input_size * input_size
    if pixel_activity.shape != (n_inputs,):
        raise ValueError(
            f"Expected {n_inputs} activity values, got {pixel_activity.shape}."
        )

    if stress_values.shape != (n_inputs,):
        raise ValueError(
            f"Expected {n_inputs} stress values, got {stress_values.shape}."
        )

    # Destinations: lowest stress to highest stress.
    stress_order = np.argsort(
        stress_values,
        kind="stable",
    )

    # Sources: highest activity to lowest activity.
    activity_order = np.argsort(
        -pixel_activity,
        kind="stable",
    )

    mapping = np.empty(n_inputs, dtype=np.int64)

    # Most active source -> least stressed destination.
    # Least active source -> most stressed destination.
    mapping[stress_order] = activity_order

    return mapping


class RemappedDataset(Dataset):
    """
    Dataset wrapper applying the same fixed pixel mapping to every sample.
    """

    def __init__(
        self,
        dataset: Dataset,
        mapping,
        mode: str,
        pixel_activity=None,
        stress_values=None,
        input_size: int = 28,
    ):
        self.dataset = dataset
        self.mapping = torch.as_tensor(mapping, dtype=torch.long)
        self.mode = mode
        self.pixel_activity = pixel_activity
        self.stress_values = stress_values
        self.input_size = int(input_size)

        n_inputs = self.input_size * self.input_size
        if self.mapping.shape != (n_inputs,):
            raise ValueError(
                f"Expected mapping shape ({n_inputs},), got {self.mapping.shape}."
            )

        expected_indices = torch.arange(n_inputs)

        if not torch.equal(
            torch.sort(self.mapping).values,
            expected_indices,
        ):
            raise ValueError(
                f"The mapping must be a permutation of indices 0 to {n_inputs-1}."
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]

        if isinstance(sample, tuple):
            image = sample[0]
            remaining_values = sample[1:]
            container_type = tuple

        elif isinstance(sample, list):
            image = sample[0]
            remaining_values = sample[1:]
            container_type = list

        else:
            image = sample
            remaining_values = None
            container_type = None

        image = prepare_image(image, input_size=self.input_size)

        # output[destination] = input[mapping[destination]]
        remapped_image = (
            image.reshape(-1)[self.mapping]
            .reshape(1, self.input_size, self.input_size)
        )

        if container_type is tuple:
            return (remapped_image, *remaining_values)

        if container_type is list:
            return [remapped_image, *remaining_values]

        return remapped_image


def remap_inputs(
    dataset: Dataset,
    mode: str = "random",
    stress_values=None,
    n_samples: int = 100,
    seed: int = 42,
    input_size: int = 28,
) -> RemappedDataset:
    """
    Return a dataset that applies one fixed pixel remapping to every image.

    Parameters
    ----------
    dataset:
        Dataset returning an image or an (image, label) sample.

    mode:
        "random" or "spread_stress".

    stress_values:
        Required for "spread_stress". One value per input pixel; accepts an array,
        tensor, list, or path to a .npy file.

    n_samples:
        Number of unremapped dataset samples used to estimate average
        pixel activity in "spread_stress" mode.

    seed:
        Seed for random sampling and random remapping.

    Returns
    -------
    RemappedDataset
        Dataset producing normalized grayscale images of shape
        [1, input_size, input_size].
    """
    if mode == "random":
        mapping = create_random_mapping(seed=seed, input_size=input_size)

        return RemappedDataset(
            dataset=dataset,
            mapping=mapping,
            mode=mode,
            input_size=input_size,
        )

    if mode == "spread_stress":
        if stress_values is None:
            raise ValueError(
                "stress_values is required when mode='spread_stress'."
            )

        stress_values = load_stress_values(stress_values, input_size=input_size)

        pixel_activity = estimate_pixel_activity(
            dataset=dataset,
            n_samples=n_samples,
            seed=seed,
            input_size=input_size,
        )

        mapping = create_spread_stress_mapping(
            pixel_activity=pixel_activity,
            stress_values=stress_values,
            input_size=input_size,
        )

        return RemappedDataset(
            dataset=dataset,
            mapping=mapping,
            mode=mode,
            pixel_activity=pixel_activity,
            stress_values=stress_values,
            input_size=input_size,
        )

    raise ValueError(
        f"Unknown mode '{mode}'. Use 'random' or 'spread_stress'."
    )
