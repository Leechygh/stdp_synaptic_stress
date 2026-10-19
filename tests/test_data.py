import unittest
from types import SimpleNamespace
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from synaptic_stress.data import cycle_classes, balanced_indices, event_frames, NMNIST


def event(x, y, p, t):
    return bytes([x, y, (p << 7) | (t >> 16), (t >> 8) & 255, t & 255])


class TestSampling(unittest.TestCase):
    def test_same_classes_across_methods_and_resume(self):
        a = SimpleNamespace(seed=118, classes_per_cycle=5, class_policy='per-cycle')
        draws = [cycle_classes(a, i) for i in range(1, 8)]
        for i, labels in enumerate(draws, 1):
            np.testing.assert_array_equal(labels, cycle_classes(a, i))
            self.assertEqual(len(set(labels)), 5)
        self.assertGreater(len({tuple(x) for x in draws}), 1)
        a.class_policy = 'fixed'
        np.testing.assert_array_equal(cycle_classes(a, 1), cycle_classes(a, 9))

    def test_subset_original_indices_and_balanced(self):
        targets = np.repeat(np.arange(10), 12)
        classes = np.array([1, 3, 5, 7, 9])
        ids = balanced_indices(targets, 25, np.random.default_rng(4), classes)
        self.assertEqual(len(set(ids)), 25)
        np.testing.assert_array_equal(np.bincount(targets[ids], minlength=10)[classes], [5]*5)
        self.assertEqual(set(targets[ids]), set(classes))
        with self.assertRaises(ValueError):
            balanced_indices(targets, 65, np.random.default_rng(4), classes)
        full = balanced_indices(targets, 60, np.random.default_rng(4), classes)
        np.testing.assert_array_equal(np.sort(full), np.flatnonzero(np.isin(targets, classes)))

    def test_binary_bins_polarity_crop_and_overflow(self):
        raw = event(7, 7, 1, 1000) + event(7, 7, 0, 1001) + event(6, 7, 1, 1000)
        frames = event_frames(raw, 20, 3)
        self.assertEqual(frames.sum(), 1)
        self.assertEqual(frames[1, 0, 0], 1)
        self.assertEqual(event_frames(raw, 20, 3, polarity='off').sum(), 1)
        self.assertEqual(event_frames(raw, 20, 3, start_ms=2).sum(), 0)
        overflow = event(0, 240, 0, 0) + event(7, 7, 1, 0)
        self.assertEqual(event_frames(overflow, 20, 10)[8, 0, 0], 1)
        with self.assertRaises(ValueError):
            event_frames(b'123', 20, 3)

    def test_zip_and_extracted_identical(self):
        a = SimpleNamespace(crop_size=20, time_steps=3, event_start_ms=0, polarity='merged')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with zipfile.ZipFile(root/'Train.zip', 'w') as z:
                for label in range(10):
                    z.writestr(f'Train/{label}/0001.bin', event(7, 7, 1, 1000))
            zipped = NMNIST(root, True, a)
            with zipfile.ZipFile(root/'Train.zip') as z:
                z.extractall(root)
            extracted = NMNIST(root, True, a)
            self.assertEqual(zipped.files, extracted.files)
            np.testing.assert_array_equal(zipped[4][0], extracted[4][0])
            self.assertEqual(zipped[4][1], 4)


if __name__ == '__main__':
    unittest.main()
