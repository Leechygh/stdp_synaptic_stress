"""Reproducible class sampling and lazy MNIST/N-MNIST input loading."""
from pathlib import Path
import zipfile
import numpy as np


def cycle_classes(args, cycle):
    if args.classes_per_cycle == 10:
        return np.arange(10)
    draw = cycle if args.class_policy == 'per-cycle' else 0
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, draw, 31337]))
    return np.sort(rng.choice(10, args.classes_per_cycle, replace=False))


def balanced_indices(targets, size, rng, classes=None):
    targets = np.asarray(targets)
    classes = np.arange(10) if classes is None else np.asarray(classes)
    if len(classes) == 0 or len(np.unique(classes)) != len(classes):
        raise ValueError('Classes must be nonempty and unique')
    eligible = np.flatnonzero(np.isin(targets, classes))
    if size > 0 and size == len(eligible):
        return rng.permutation(eligible)
    if size <= 0 or size % len(classes):
        raise ValueError(f'Subset size must be positive and divisible by {len(classes)}')
    capacities = [np.count_nonzero(targets == label) for label in classes]
    quota = size // len(classes)
    if min(capacities) < quota:
        raise ValueError(f'Requested {size} samples for classes {classes.tolist()}; '
                         f'maximum balanced size is {min(capacities)*len(classes)}. '
                         f'Use a smaller limit (e.g. --test-limit 4000 for five MNIST classes). '
                         'Sampling never duplicates examples.')
    selected = []
    for label in classes:
        selected.extend(rng.choice(np.flatnonzero(targets == label), quota, replace=False).tolist())
    return rng.permutation(np.asarray(selected, dtype=np.int64))


def event_frames(raw, crop_size, time_steps, start_ms=0, polarity='merged'):
    """ATIS five-byte events -> binary 1 ms bins; crop the 34x34 sensor.

    Timestamp origin is the recording origin (not the first surviving event).
    Multiple same-pixel events in a bin become one spike; merged combines ON/OFF.
    """
    data = np.frombuffer(raw, dtype=np.uint8)
    if data.size % 5:
        raise ValueError('N-MNIST event file length must be divisible by five')
    data = data.reshape(-1, 5).astype(np.int64)
    x, y = data[:, 0], data[:, 1]
    pol = data[:, 2] >> 7
    stamp = ((data[:, 2] & 127) << 16) | (data[:, 3] << 8) | data[:, 4]
    overflow = y == 240
    stamp += np.cumsum(overflow) * (1 << 13)
    t = stamp // 1000 - start_ms
    offset = (34 - crop_size) // 2
    x, y = x - offset, y - offset
    valid = (~overflow) & (t >= 0) & (t < time_steps) & (x >= 0) & (x < crop_size) & (y >= 0) & (y < crop_size)
    if polarity != 'merged':
        valid &= pol == (1 if polarity == 'on' else 0)
    frames = np.zeros((time_steps, crop_size, crop_size), dtype=np.float32)
    frames[t[valid], y[valid], x[valid]] = 1
    return frames


class NMNIST:
    """Read Train/0/*.bin and Test/0/*.bin, or Train.zip and Test.zip."""
    def __init__(self, root, train, args):
        self.args = args
        root = Path(root)
        split = 'Train' if train else 'Test'
        folder, archive = root / split, root / (split + '.zip')
        self.archive = None
        self._handle = None
        if folder.is_dir():
            self.files = sorted(str(p.relative_to(root)) for p in folder.rglob('*.bin')
                                if p.parent.name in list(map(str, range(10))))
        elif archive.is_file():
            self.archive = archive
            with zipfile.ZipFile(archive) as z:
                self.files = sorted(n for n in z.namelist() if n.lower().endswith('.bin')
                                    and Path(n).parent.name in list(map(str, range(10))))
        else:
            raise FileNotFoundError(f'Provide {folder}/0/*.bin ... /9/*.bin or {archive}')
        self.root = root
        self.targets = np.asarray([int(Path(n).parent.name) for n in self.files])
        if set(self.targets) != set(range(10)):
            raise ValueError(f'{split} must contain all ten digit classes')

    def __len__(self):
        return len(self.files)

    def __getstate__(self):
        return {**self.__dict__, '_handle': None}

    def __getitem__(self, index):
        import torch
        if self.archive:
            if self._handle is None:
                self._handle = zipfile.ZipFile(self.archive)
            raw = self._handle.read(self.files[index])
        else:
            raw = (self.root / self.files[index]).read_bytes()
        a = self.args
        return torch.from_numpy(event_frames(raw, a.crop_size, a.time_steps, a.event_start_ms, a.polarity)), int(self.targets[index])


def make_datasets(args):
    if args.dataset == 'nmnist':
        train = NMNIST(args.data_dir, True, args)
        test = None if args.train_only else NMNIST(args.data_dir, False, args)
    else:
        from torchvision import datasets, transforms
        transform = transforms.Compose([transforms.CenterCrop(args.crop_size), transforms.ToTensor()])
        cls = {'mnist': datasets.MNIST, 'kmnist': datasets.KMNIST}[args.dataset]
        train = cls(root=args.data_dir, train=True, download=True, transform=transform)
        test = None if args.train_only else cls(root=args.data_dir, train=False, download=True, transform=transform)
    return train, test, list(map(str, range(10)))
