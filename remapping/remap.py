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


def create_local_field_mapping(pixel_activity, stress_values, field_pixels,
                               mode="spread_stress", seed=42):
    """Assign complete source fields, then permute pixels within each field.

    field_pixels: [locations, kernel_size**2], original image indices in
    physical-slot order. stress_values: [locations, kernel_size**2], mean
    cumulative wear across the competing filters at each physical input slot.
    Returns destination-group -> source-location and destination-slot ->
    source-image-pixel maps. Overlapping source fields remain independent.
    """
    pixels = np.asarray(field_pixels, dtype=np.int64)
    activity = np.asarray(pixel_activity, dtype=np.float64).reshape(-1)
    stress = np.asarray(stress_values, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape != stress.shape or pixels.size == 0:
        raise ValueError("field_pixels and stress_values must have equal nonempty [L,K] shapes")
    if np.any(pixels < 0) or np.any(pixels >= activity.size):
        raise ValueError("Invalid field pixel indices")
    if not np.isfinite(activity).all() or not np.isfinite(stress).all() or np.any(stress < 0):
        raise ValueError("Activity/wear must be finite, and wear nonnegative")
    if any(np.unique(row).size != pixels.shape[1] for row in pixels):
        raise ValueError("Pixels within a source field must be unique")
    n_fields, n_pixels = pixels.shape
    source_activity = activity[pixels]
    field_activity = source_activity.mean(axis=1)
    field_stress = stress.mean(axis=1)
    field_assignment = np.arange(n_fields, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if mode == "spread_stress":
        destinations = np.argsort(field_stress, kind="stable")
        sources = np.argsort(-field_activity, kind="stable")
        field_assignment[destinations] = sources
    elif mode == "random":
        field_assignment = rng.permutation(n_fields)
    elif mode != "no_remap":
        raise ValueError("mode must be no_remap, random or spread_stress")
    pixel_mapping = np.empty_like(pixels)
    for destination, source in enumerate(field_assignment):
        order = np.arange(n_pixels)
        if mode == "spread_stress":
            destination_order = np.argsort(stress[destination], kind="stable")
            source_order = np.argsort(-source_activity[source], kind="stable")
            order[destination_order] = source_order
        elif mode == "random":
            order = rng.permutation(n_pixels)
        pixel_mapping[destination] = pixels[source, order]
    return field_assignment, pixel_mapping, field_activity, field_stress


def remap_local_fields(dataset, field_pixels, stress_values, *, mode="spread_stress",
                      n_samples=1000, seed=42, input_size=20):
    """Estimate activity using training images only, and build local routing.

    The dataset itself stays unchanged: apply the returned routes in the SNN,
    after Poisson encoding, so an overlapping image pixel shares its spike train.
    """
    activity = estimate_pixel_activity(dataset, n_samples, seed, input_size)
    assignment, pixels, field_activity, field_stress = create_local_field_mapping(
        activity, stress_values, field_pixels, mode, seed)
    routes = np.tile(np.arange(input_size * input_size), (len(assignment), 1))
    for destination, slots in enumerate(np.asarray(field_pixels)):
        routes[destination, slots] = pixels[destination]
    return {
        "input_routes": routes,
        "field_assignment": assignment,
        "field_pixel_mapping": pixels,
        "source_field_activity": field_activity,
        "physical_field_stress": field_stress,
        "physical_pixel_stress": np.asarray(stress_values),
        "unremapped_input_activity": activity,
    }
