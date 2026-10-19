"""End-to-end synthetic event files; no downloaded dataset required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from synaptic_stress import campaign
from tests.test_data import event


class TestEventCampaign(unittest.TestCase):
    def test_five_class_resume_and_frozen_inference(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root/'data'
            raw = b''.join(event(x, y, 1, t*1000) for t in range(6)
                           for x in range(15, 19) for y in range(15, 19))
            for split in ('Train', 'Test'):
                for label in range(10):
                    folder = data/split/str(label)
                    folder.mkdir(parents=True)
                    for i in range(3):
                        (folder/f'{i}.bin').write_bytes(raw)
            common = ['--dataset', 'nmnist', '--data-dir', str(data), '--classes-per-cycle', '5',
                      '--crop-size', '4', '--kernel-size', '2', '--stride', '2', '--n-filters', '2',
                      '--time-steps', '6', '--train-limit', '10', '--assign-limit', '10', '--test-limit', '10',
                      '--threads', '1', '--max-plotted-neurons', '1', '--exc-threshold', '-64.9',
                      '--failure-mode', 'hrs', '--failure-after-updates', '1',
                      '--significant-update-threshold', '0.000001', '--remap-method', 'spread_stress']
            whole, split = root/'whole', root/'split'
            # Keep pipeline/checkpoint tests fast; plotting is covered by legacy campaign tests.
            with patch.object(campaign.core, 'plot_local_maps'), patch.object(campaign.core, 'plot_aggregate_heatmap'), patch.object(campaign.core, 'plot_confusion'), patch.object(campaign, 'save_histogram'):
                campaign.main(common + ['--output-dir', str(whole), '--epochs', '2'])
                campaign.main(common + ['--output-dir', str(split), '--epochs', '1'])
                campaign.main(['--resume', str(split), '--epochs', '2'])
            for cycle in (1, 2):
                left, right = whole/f'{cycle:02d}_nmnist', split/f'{cycle:02d}_nmnist'
                labels = json.loads((left/'classes.json').read_text())['original_labels']
                self.assertEqual(len(labels), 5)
                for splitname in ('train', 'assign', 'test'):
                    ids = np.load(left/f'{splitname}_indices.npy')
                    original_targets = np.repeat(np.arange(10), 3)[ids]
                    self.assertEqual(set(original_targets), set(labels))
                    np.testing.assert_array_equal(np.bincount(original_targets, minlength=10)[labels], [2]*5)
                matrix = np.load(left/'soft_2gram_confusion.npy')
                self.assertEqual(matrix.shape, (5, 5))
                self.assertEqual(matrix.sum(), 10)
                for name in ('weights', 'cumulative_significant_updates', 'failed_synapses', 'input_routes', 'train_indices', 'assign_indices', 'test_indices'):
                    np.testing.assert_array_equal(np.load(left/f'{name}.npy'), np.load(right/f'{name}.npy'))
                self.assertEqual(json.loads((left/'metrics.json').read_text())['accuracy'], json.loads((right/'metrics.json').read_text())['accuracy'])


if __name__ == '__main__':
    unittest.main()
