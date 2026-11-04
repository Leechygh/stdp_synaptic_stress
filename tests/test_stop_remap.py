"""Branch/policy regression tests; no PyTorch or datasets required."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from synaptic_stress.branch_stop_remap import create_branch
from synaptic_stress.remap_policy import effective_remap_method


class StopRemapTests(unittest.TestCase):
    def source(self, root, mode='lrs', failures=True):
        src = root / 'source'
        src.mkdir()
        cfg = dict(remap_method='spread_stress', failure_mode=mode,
                   full_snn_reset_between_cycles=True, failure_after_updates=5,
                   seed=0, classes_per_cycle=5, nu_pre=.012, nu_post=.003,
                   stop_on_failure=True)
        (src / 'config.json').write_text(json.dumps(cfg))
        rows = []
        for cycle in range(1, 4):
            stage = src / f'{cycle:02d}_mnist'
            stage.mkdir()
            counts = np.array([[cycle + 3 if failures else cycle, 0]], dtype=np.int64)
            failed = counts >= 5
            row = dict(epoch=cycle, accuracy=.8, cumulative_significant_updates=int(counts.sum()),
                       cumulative_failed_synapses=int(failed.sum()))
            rows.append(row)
            (stage / 'metrics.json').write_text(json.dumps(row))
            (stage / 'local_diehl_cook_conductance.pth').write_bytes(b'not unpickled')
            for name, a in dict(connection_mask=np.array([[True, False]]),
                                cumulative_significant_updates=counts,
                                cumulative_absolute_changes=counts.astype(float),
                                failed_synapses=failed).items():
                np.save(stage / (name + '.npy'), a)
        (src / 'summary.json').write_text(json.dumps(rows))
        return src

    def test_policy(self):
        self.assertEqual(effective_remap_method('spread_until_failure', 1, 0), 'no_remap')
        self.assertEqual(effective_remap_method('spread_until_failure', 2, 0), 'spread_stress')
        for cycle in (3, 4, 30):
            self.assertEqual(effective_remap_method('spread_until_failure', cycle, 1), 'no_remap')
        self.assertEqual(effective_remap_method('spread_stress', 3, 1), 'spread_stress')

    def test_auto_prefix_preserves_source_and_scientific_settings(self):
        for mode in ('lrs', 'mrs'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = self.source(root, mode)
                before = {p.relative_to(src): p.read_bytes() for p in src.rglob('*') if p.is_file()}
                dst = root / 'branch'
                result = create_branch(src, dst, 30)
                self.assertEqual(result['first_failure_cycle'], 2)
                self.assertFalse((dst / '03_mnist').exists())
                cfg = json.loads((dst / 'config.json').read_text())
                self.assertEqual(cfg['failure_mode'], mode)
                self.assertEqual(cfg['nu_pre'], .012)
                self.assertEqual(cfg['classes_per_cycle'], 5)
                self.assertFalse(cfg['stop_on_failure'])
                for name, data in before.items():
                    self.assertEqual((src / name).read_bytes(), data)
                    if str(name).startswith(('01_', '02_')):
                        self.assertEqual((dst / name).read_bytes(), data)

    def test_earlier_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = create_branch(self.source(root), root / 'branch', 30, 1)
            self.assertIsNone(result['first_failure_cycle'])
            self.assertEqual(result['inherited_through_cycle'], 1)

    def test_no_failures_inherits_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = create_branch(self.source(root, failures=False), root / 'branch', 30)
            self.assertEqual(result['inherited_through_cycle'], 3)
            self.assertIsNone(result['first_failure_cycle'])

    def test_reject_late_prefix_without_creating_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self.source(root)
            with self.assertRaisesRegex(ValueError, 'after the first failure'):
                create_branch(src, root / 'branch', 30, 3)
            self.assertFalse((root / 'branch').exists())

    def test_reject_inconsistent_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self.source(root)
            np.save(src / '02_mnist/failed_synapses.npy', np.array([[False, False]]))
            with self.assertRaisesRegex(ValueError, 'disagree'):
                create_branch(src, root / 'branch', 30)
            self.assertFalse((root / 'branch').exists())

    def test_existing_destination_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = self.source(root)
            with self.assertRaises(ValueError):
                create_branch(src, src, 30)


if __name__ == '__main__':
    unittest.main()
