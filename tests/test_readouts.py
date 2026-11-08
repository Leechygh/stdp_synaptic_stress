import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from synaptic_stress import campaign, evaluate_readouts as readouts
from tests.test_hardware import FakeMNIST


class TestReadouts(unittest.TestCase):
    def test_soft_votes_use_distribution_and_spike_frequency(self):
        counts = np.array([[8, 2], [0, 4], [0, 0]])
        prediction, votes = readouts.predict_soft_1gram([0, 0, 1, 2], counts)
        np.testing.assert_allclose(votes, [1.6, 1.4])
        self.assertEqual(prediction, 0)
        prediction, votes = readouts.predict_soft_1gram([], counts)
        self.assertEqual(prediction, 0)
        np.testing.assert_array_equal(votes, [0, 0])

    def test_silence_and_unknown_neurons_are_reported(self):
        import argparse
        args = argparse.Namespace(label_map={4: 0, 9: 1})
        net = type('Network', (), {'exc_neurons': type('Node', (), {'theta_plus': .1, 'tau_theta': 1e6})()})()
        loader = [(torch.zeros(1), torch.tensor([9])), (torch.zeros(1), torch.tensor([4]))]
        with patch.object(readouts.core, 'run_evaluation_sample', side_effect=[([], 2), ([1], 0)]):
            metrics, matrices, rows, silent = readouts.compare_readouts(net, loader, {}, np.array([[1, 1], [0, 0]]), [4, 9], args, 'cpu')
        self.assertEqual(silent, {'4': 0, '9': 1})
        for values in metrics.values():
            self.assertEqual(values['no_vote_samples'], 2)
            self.assertEqual(values['accuracy'], .5)
            self.assertEqual(values['accuracy_counting_no_decision_as_wrong'], 0)
        self.assertTrue(rows[1]['soft_1gram_no_decision'])
        self.assertFalse(rows[1]['silent'])

    def test_cli_replays_original_two_gram_without_mutating_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'run'
            with patch.object(campaign.core, 'make_datasets', side_effect=lambda args: (FakeMNIST(), FakeMNIST(False), list(map(str, range(10))))), \
                 patch.object(campaign.core, 'plot_local_maps'), patch.object(campaign.core, 'plot_aggregate_heatmap'), \
                 patch.object(campaign.core, 'plot_confusion'), patch.object(campaign, 'save_histogram'):
                campaign.main(['--output-dir', str(root), '--architecture', 'diehl_cook', '--n-hidden', '3',
                    '--crop-size', '4', '--epochs', '1', '--train-limit', '10', '--assign-limit', '10',
                    '--test-limit', '10', '--time-steps', '12', '--max-rate-hz', '500', '--threads', '1',
                    '--exc-threshold', '-64.9', '--failure-mode', 'none', '--theta-scale', '0.5'])
                stage = root/'01_mnist'
                checkpoint = stage/'local_diehl_cook_conductance.pth'
                before = checkpoint.read_bytes()
                readouts.main(['--checkpoint', str(stage)])
            self.assertEqual(before, checkpoint.read_bytes())
            np.testing.assert_array_equal(np.load(stage/'soft_2gram_confusion.npy'),
                np.load(stage/'readout_comparison'/'soft_2gram_confusion.npy'))
            result = json.loads((stage/'readout_comparison'/'metrics.json').read_text())
            self.assertEqual(result['theta_scale'], .5)
            self.assertEqual(result['soft_1gram']['tested'], 10)
            self.assertEqual(result['soft_2gram']['tested'], 10)
            self.assertTrue((stage/'readout_comparison'/'predictions.csv').exists())


if __name__ == '__main__':
    unittest.main()
