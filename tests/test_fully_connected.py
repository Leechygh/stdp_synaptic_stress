"""Fully connected topology, routed physical wear, and campaign regression tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from synaptic_stress import campaign
from synaptic_stress.model import DiehlAndCookConductanceSJ, LocalDiehlAndCookConductanceSJ
from tests.test_hardware import FakeMNIST


class TestFullyConnected(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_default_topology_and_identical_dynamics(self):
        default = DiehlAndCookConductanceSJ()
        self.assertEqual(default.n_neurons, 400)
        self.assertEqual(default.n_physical_synapses, 160000)
        self.assertTrue(default.connection_mask.all())
        self.assertEqual(default.exc_neurons.group_size, 400)
        # A full-image local receptive field is exactly the same dynamics/STDP.
        kwargs = dict(nu=(0.012, 0.003), tau=20, theta_plus=0.035)
        torch.manual_seed(7)
        fc = DiehlAndCookConductanceSJ((4, 4), n_hidden=3, **kwargs)
        torch.manual_seed(7)
        local = LocalDiehlAndCookConductanceSJ((4, 4), kernel_size=4, n_filters=3, **kwargs)
        x = (torch.rand(80, 1, 16) < 0.5).float()
        a, b = fc(x, learn=True), local(x, learn=True)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        for key in fc.state_dict():
            torch.testing.assert_close(fc.state_dict()[key], local.state_dict()[key], rtol=0, atol=0)
        self.assertGreater(fc.cumulative_absolute_changes.sum().item(), 0)

    def test_independent_synapse_permutations_and_wear_order(self):
        net = DiehlAndCookConductanceSJ((2, 2), n_hidden=2)
        net.significant_update_counts.copy_(torch.tensor([[30, 10, 20, 0], [0, 20, 10, 30]]))
        dataset = [(torch.tensor([[[0.1, 0.8], [0.3, 0.6]]]), 0)]
        before = {k: v.clone() for k, v in net.state_dict().items()}
        result = campaign.fully_connected_routing(net, dataset, [0], 'spread_stress', 4)
        np.testing.assert_array_equal(result['input_routes'], [[0, 3, 2, 1], [1, 2, 3, 0]])
        for key, value in before.items():
            torch.testing.assert_close(net.state_dict()[key], value)
        for mode in ('random', 'no_remap', 'spread_stress'):
            r = campaign.fully_connected_routing(net, dataset, [0], mode, 4)['input_routes']
            np.testing.assert_array_equal(np.sort(r, axis=1), [[0, 1, 2, 3]] * 2)
            np.testing.assert_array_equal(r, campaign.fully_connected_routing(net, dataset, [0], mode, 4)['input_routes'])
        net.set_input_routes(result['input_routes'])
        with self.assertRaises(ValueError):
            net.set_input_routes([[0, 0, 2, 3], [0, 1, 2, 3]])

    def test_routed_current_stdp_failures_and_reload(self):
        for mode, endpoint in [('lrs', 1.), ('hrs', .1), ('mrs', .55)]:
            net = DiehlAndCookConductanceSJ((2, 2), n_hidden=2, w_min=.1,
                nu=(.2, .4), failure_mode=mode, failure_after_updates=1,
                significant_update_threshold=1e-6)
            net.set_input_routes([[3, 2, 1, 0], [0, 1, 2, 3]])
            x = torch.tensor([[1., 0., 0., 0.]])
            with torch.no_grad():
                net.input_exc.weight.fill_(.2)
                net.input_exc.weight[0, 3] = .4
            net.single_step(x)
            torch.testing.assert_close(net.exc_neurons.v, torch.tensor([[-64.6, -64.8]]))
            net.reset_state()
            net._ensure_sequence_state(x)
            net.stdp_step(x, torch.zeros(1, 2))
            net.stdp_step(torch.zeros_like(x), torch.ones(1, 2))
            expected = torch.zeros(2, 4, dtype=torch.bool)
            expected[0, 3] = expected[1, 0] = True
            self.assertTrue(torch.equal(net.failed_synapses, expected))
            torch.testing.assert_close(net.input_exc.weight[expected], torch.full((2,), endpoint))
            wear = net.significant_update_counts.clone()
            net.set_input_routes(net.connected_input_indices)
            self.assertTrue(torch.equal(net.failed_synapses, expected))
            self.assertTrue(torch.equal(net.significant_update_counts, wear))
            net.set_input_routes([[3, 2, 1, 0], [0, 1, 2, 3]])
            clone = DiehlAndCookConductanceSJ((2, 2), n_hidden=2, w_min=.1, failure_mode=mode)
            clone.load_state_dict(net.state_dict())
            self.assertFalse(clone._identity_routes)
            for key in net.state_dict():
                torch.testing.assert_close(clone.state_dict()[key], net.state_dict()[key])

    def test_campaign_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ['--architecture', 'diehl_cook', '--n-hidden', '3', '--crop-size', '4',
                '--epochs', '2', '--train-limit', '10', '--assign-limit', '10', '--test-limit', '10',
                '--time-steps', '12', '--max-rate-hz', '500', '--threads', '1',
                '--exc-threshold', '-64.9', '--failure-mode', 'mrs', '--failure-after-updates', '1',
                '--significant-update-threshold', '0.000001', '--remap-method', 'spread_stress']
            with patch.object(campaign.core, 'make_datasets', side_effect=lambda args: (FakeMNIST(), FakeMNIST(False), list(map(str, range(10))))), \
                 patch.object(campaign.core, 'plot_local_maps'), patch.object(campaign.core, 'plot_aggregate_heatmap'), \
                 patch.object(campaign.core, 'plot_confusion'), patch.object(campaign, 'save_histogram'), patch.object(campaign, 'save_summary', side_effect=lambda directory, rows: campaign.atomic_json(directory/'summary.json', rows)):
                campaign.main(common + ['--output-dir', str(root/'whole')])
                campaign.main(common + ['--output-dir', str(root/'split'), '--epochs', '1'])
                campaign.main(['--resume', str(root/'split'), '--epochs', '2'])
            cfg = json.loads((root/'split'/'config.json').read_text())
            self.assertEqual(cfg['architecture'], 'diehl_cook')
            self.assertEqual(cfg['model'], 'DiehlAndCookConductanceSJ')
            for cycle in (1, 2):
                left, right = [root/run/f'{cycle:02d}_mnist' for run in ('whole', 'split')]
                for name in ('weights', 'input_routes', 'cumulative_significant_updates', 'failed_synapses', 'soft_2gram_confusion'):
                    np.testing.assert_array_equal(np.load(left/f'{name}.npy'), np.load(right/f'{name}.npy'))
                self.assertEqual(np.load(left/'soft_2gram_confusion.npy').sum(), 10)
            with self.assertRaises(SystemExit):
                campaign.parse_args(['--resume', str(root/'split'), '--n-hidden', '4'])
            # Old configs must never silently permit switching topology on resume.
            cfg.pop('architecture'); cfg.pop('n_hidden')
            (root/'split'/'config.json').write_text(json.dumps(cfg))
            with self.assertRaises(SystemExit):
                campaign.parse_args(['--resume', str(root/'split'), '--architecture', 'diehl_cook'])


if __name__ == '__main__':
    unittest.main()
