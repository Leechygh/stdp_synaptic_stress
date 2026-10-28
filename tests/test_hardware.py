"""Run with python -m unittest tests.test_hardware -v."""
import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset

from synaptic_stress.model import LocalDiehlAndCookConductanceSJ, soft_clip_weights
from synaptic_stress import campaign


class FakeMNIST(Dataset):
    def __init__(self, train=True):
        self.targets = torch.arange(10).repeat_interleave(6 if train else 3)
        self.images = torch.rand(len(self.targets), 1, 4, 4,
                                 generator=torch.Generator().manual_seed(11 if train else 12))
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, i):
        return self.images[i], self.targets[i]


def small_model(mode="none", **kwargs):
    return LocalDiehlAndCookConductanceSJ(input_shape=(4,4), kernel_size=2, stride=2,
                n_filters=2, w_min=0.1, nu=(0.2,0.4), failure_mode=mode,
                failure_after_updates=1, significant_update_threshold=1e-6, **kwargs)


class TestHardwareFailures(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)

    def pair_update(self, net, *, pre_first=True):
        x = torch.ones(1, net.n_input)
        y = torch.ones(1, net.n_neurons)
        net.reset_state()
        net._ensure_sequence_state(x)
        if pre_first:
            net.stdp_step(x, torch.zeros_like(y))
            net.stdp_step(torch.zeros_like(x), y)
        else:
            net.stdp_step(torch.zeros_like(x), y)
            net.stdp_step(x, torch.zeros_like(y))

    def test_fault_endpoints_permanent_and_counters_stop(self):
        for mode, endpoint in (("lrs", 1.0), ("hrs", 0.1), ("mrs", 0.55)):
            with self.subTest(mode=mode):
                net = small_model(mode)
                self.pair_update(net)
                mask = net.connection_mask
                self.assertTrue(net.failed_synapses[mask].all())
                self.assertTrue((net.input_exc.weight[mask] == endpoint).all())
                self.assertTrue((net.significant_update_counts[mask] == 1).all())
                before = net.cumulative_absolute_changes.clone()
                theta = net.exc_neurons.theta.clone()
                for _ in range(3):
                    self.pair_update(net, pre_first=False)
                net.reset_state()
                net.set_input_routes(net.connected_input_indices[::net.n_filters].flip(0))
                self.assertTrue((net.input_exc.weight[mask] == endpoint).all())
                self.assertTrue(torch.equal(before, net.cumulative_absolute_changes))
                self.assertTrue(torch.equal(theta, net.exc_neurons.theta))
                self.assertTrue((net.input_exc.weight[~mask] == 0).all())
                restored = small_model(mode)
                restored.load_state_dict(net.state_dict())
                self.assertTrue(torch.equal(restored.failed_synapses, net.failed_synapses))
                self.assertFalse(restored._identity_routes)
                self.pair_update(restored)
                self.assertTrue((restored.input_exc.weight[mask] == endpoint).all())

    def test_ltd_uses_past_post_trace_and_no_same_step_pair(self):
        net = small_model()
        mask = net.connection_mask
        old = net.input_exc.weight.clone()
        x = torch.ones(1, net.n_input)
        y = torch.ones(1, net.n_neurons)
        net._ensure_sequence_state(x)
        net.stdp_step(x, y)
        self.assertTrue(torch.equal(old, net.input_exc.weight))
        self.pair_update(net, pre_first=False)
        self.assertTrue((net.input_exc.weight[mask] < old[mask]).all())
        self.assertFalse(net.failed_synapses.any())

    def test_effective_update_excludes_fault_jump(self):
        net = small_model("lrs")
        old = net.input_exc.weight.clone()
        expected = soft_clip_weights(old[net.connection_mask],
                    torch.full_like(old[net.connection_mask], 0.4*np.exp(-1/20)),
                    torch.zeros_like(old[net.connection_mask]), 0.1, 1.0)
        self.pair_update(net)
        self.assertTrue(torch.allclose(net.cumulative_absolute_changes[net.connection_mask].float(),
                                      (expected-old[net.connection_mask]).abs()))

    def test_bounds_and_inference_are_nonplastic(self):
        net = small_model()
        for i in range(8):
            self.pair_update(net, pre_first=i % 2 == 0)
        w = net.input_exc.weight[net.connection_mask]
        self.assertTrue(((w >= 0.1) & (w <= 1)).all())
        net.reset_state()
        before = net.significant_update_counts.clone()
        weights = net.input_exc.weight.clone()
        with torch.no_grad():
            net(torch.ones(5, 1, 16), learn=False)
        self.assertTrue(torch.equal(before, net.significant_update_counts))
        self.assertTrue(torch.equal(weights, net.input_exc.weight))

    def test_failure_occurs_at_exact_threshold(self):
        net = small_model("hrs")
        net.failure_after_updates = 3
        for i in range(1, 4):
            self.pair_update(net)
            self.assertTrue((net.significant_update_counts[net.connection_mask] == i).all())
            self.assertEqual(bool(net.failed_synapses.any()), i == 3)

    def test_mrs_exact_threshold_and_fault_jump_excluded(self):
        net = small_model("mrs")
        net.failure_after_updates = 3
        for count in (1, 2):
            self.pair_update(net)
            self.assertFalse(net.failed_synapses.any())
            self.assertTrue((net.significant_update_counts[net.connection_mask] == count).all())
        before = net.input_exc.weight.detach().clone()
        history = net.cumulative_absolute_changes.clone()
        expected = soft_clip_weights(before[net.connection_mask],
                    torch.full_like(before[net.connection_mask], 0.4*np.exp(-1/20)),
                    torch.zeros_like(before[net.connection_mask]), 0.1, 1.0)
        self.pair_update(net)
        self.assertTrue(net.failed_synapses[net.connection_mask].all())
        self.assertTrue((net.input_exc.weight[net.connection_mask] == 0.55).all())
        self.assertTrue((net.significant_update_counts[net.connection_mask] == 3).all())
        self.assertTrue(torch.allclose(
            (net.cumulative_absolute_changes-history)[net.connection_mask].float(),
            (expected-before[net.connection_mask]).abs()))

    def test_routing_pairs_only_assigned_sources(self):
        net = small_model()
        routes = net.connected_input_indices[::net.n_filters].flip(0)
        net.set_input_routes(routes)
        x = torch.zeros(1,16)
        x[0, routes[0,0]] = 1
        y = torch.zeros(1, net.n_neurons)
        y[0,0] = 1
        net._ensure_sequence_state(x)
        net.stdp_step(x, torch.zeros_like(y))
        old = net.input_exc.weight.clone()
        net.stdp_step(torch.zeros_like(x), y)
        changed = (old != net.input_exc.weight).nonzero()
        self.assertEqual(changed.tolist(), [[0, int(net.connected_input_indices[0,0])]])


class TestBalancedSampling(unittest.TestCase):
    def test_full_imbalanced_split_uses_each_sample_once(self):
        # 60k training and 10k test requests both exceed the smallest class quota.
        for counts in ([5900, 6100] * 5, [900, 1100] * 5):
            targets = np.repeat(np.arange(10), counts)
            first = campaign.balanced_indices(targets, len(targets), np.random.default_rng(7))
            same = campaign.balanced_indices(targets, len(targets), np.random.default_rng(7))
            other = campaign.balanced_indices(targets, len(targets), np.random.default_rng(8))
            np.testing.assert_array_equal(np.sort(first), np.arange(len(targets)))
            np.testing.assert_array_equal(np.bincount(targets[first]), counts)
            np.testing.assert_array_equal(first, same)
            self.assertFalse(np.array_equal(first, other))

    def test_partial_sampling_preserves_previous_rng_behavior(self):
        targets = np.repeat(np.arange(10), [5900, 6100] * 5)
        for size in (5000, 10000):
            legacy_rng = np.random.default_rng(7)
            selected = []
            for label in range(10):
                selected.extend(legacy_rng.choice(np.flatnonzero(targets == label),
                                                 size // 10, replace=False).tolist())
            expected = legacy_rng.permutation(np.asarray(selected, dtype=np.int64))
            actual = campaign.balanced_indices(targets, size, np.random.default_rng(7))
            np.testing.assert_array_equal(actual, expected)

    def test_exact_balance_unique_reproducible_and_fresh(self):
        targets = np.repeat(np.arange(10), 30)
        first = campaign.balanced_indices(targets, 100, np.random.default_rng(1))
        same = campaign.balanced_indices(targets, 100, np.random.default_rng(1))
        second = campaign.balanced_indices(targets, 100, np.random.default_rng(2))
        np.testing.assert_array_equal(first, same)
        np.testing.assert_array_equal(np.bincount(targets[first]), np.full(10,10))
        self.assertEqual(len(np.unique(first)), 100)
        self.assertFalse(np.array_equal(first, second))
        with self.assertRaises(ValueError):
            campaign.balanced_indices(targets, 301, np.random.default_rng(1))
        with self.assertRaises(ValueError):
            campaign.balanced_indices(targets, 310, np.random.default_rng(1))

    def test_local_routes_preserve_whole_fields(self):
        net = small_model()
        ds = FakeMNIST()
        ids = np.arange(20)
        fields = net.connected_input_indices[::net.n_filters].numpy()
        for mode in ("no_remap", "random", "spread_stress"):
            routing = campaign.local_routing(net, ds, ids, mode, 1)
            assignment = routing["field_assignment"]
            self.assertEqual(sorted(assignment.tolist()), list(range(net.n_locations)))
            for dest, source in enumerate(assignment):
                np.testing.assert_array_equal(np.sort(routing["input_routes"][dest]),
                                              np.sort(fields[source]))

    def test_full_lifecycle_reset_preserves_only_device_history(self):
        for mode in ("none", "lrs", "hrs", "mrs"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                args = campaign.parse_args([
                    "--output-dir", folder, "--crop-size", "4", "--kernel-size", "2",
                    "--stride", "2", "--n-filters", "2", "--failure-mode", mode])
                original = campaign.fresh_lifecycle_network(args, torch.device("cpu"))
                pristine_weights = original.input_exc.weight.detach().clone()
                pristine_theta = original.exc_neurons.theta.detach().clone()
                with torch.no_grad():
                    original.input_exc.weight[original.connection_mask] = 0.73
                    original.exc_neurons.theta.add_(25.0)
                    original.significant_update_counts[original.connection_mask] = 17
                    original.cumulative_absolute_changes[original.connection_mask] = 2.5
                    if mode != "none":
                        idx = original.connection_mask.nonzero()[0]
                        original.failed_synapses[idx[0], idx[1]] = True
                original.set_input_routes(original.connected_input_indices[::original.n_filters].flip(0))
                renewed = campaign.fresh_lifecycle_network(args, torch.device("cpu"), original)
                self.assertIsNot(renewed, original)
                healthy = renewed.connection_mask & ~renewed.failed_synapses
                self.assertTrue(torch.equal(renewed.input_exc.weight[healthy], pristine_weights[healthy]))
                self.assertTrue(torch.equal(renewed.exc_neurons.theta, pristine_theta))
                self.assertTrue(renewed._identity_routes)
                for name in ("significant_update_counts", "cumulative_absolute_changes", "failed_synapses"):
                    self.assertTrue(torch.equal(getattr(renewed, name), getattr(original, name)))
                if mode != "none":
                    endpoint = {"lrs": 1.0, "hrs": args.w_min, "mrs": (1.0 + args.w_min) / 2}[mode]
                    self.assertTrue((renewed.input_exc.weight[renewed.failed_synapses] == endpoint).all())
                self.assertTrue((renewed.input_exc.weight[~renewed.connection_mask] == 0).all())

    def test_stop_after_completed_failure_cycle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "run"
            with patch.object(campaign.core, "make_datasets",
                              side_effect=lambda args: (FakeMNIST(), FakeMNIST(False), list(map(str, range(10))))):
                campaign.main(["--output-dir", str(root), "--epochs", "3", "--stop-on-failure",
                               "--crop-size", "4", "--kernel-size", "2", "--stride", "2",
                               "--n-filters", "2", "--time-steps", "6", "--train-limit", "20",
                               "--assign-limit", "20", "--test-limit", "20", "--threads", "1",
                               "--exc-threshold", "-64.9", "--max-rate-hz", "1000",
                               "--max-retries", "0", "--max-plotted-neurons", "4",
                               "--failure-mode", "lrs", "--failure-after-updates", "1",
                               "--significant-update-threshold", "0.000001"])
                rows = json.loads((root / "summary.json").read_text())
                self.assertEqual(len(rows), 1)
                self.assertGreater(rows[0]["cumulative_failed_synapses"], 0)
                self.assertIsNotNone(rows[0]["accuracy"])
                self.assertTrue((root / "01_mnist" / "local_diehl_cook_conductance.pth").exists())
                self.assertFalse((root / "02_mnist").exists())
                campaign.main(["--resume", str(root), "--epochs", "5"])
                self.assertFalse((root / "02_mnist").exists())
                campaign.main(["--resume", str(root), "--epochs", "2", "--no-stop-on-failure"])
                self.assertTrue((root / "02_mnist" / "metrics.json").exists())

    def test_mrs_resume_matches_uninterrupted_campaign(self):
        self.test_resume_matches_uninterrupted_campaign(mode="mrs")

    def test_resume_matches_uninterrupted_campaign(self, mode="lrs"):
        with tempfile.TemporaryDirectory() as folder:
            whole = Path(folder) / "whole"
            split = Path(folder) / "split"
            common = ["--crop-size", "4", "--kernel-size", "2", "--stride", "2",
                      "--n-filters", "2", "--time-steps", "6", "--train-limit", "20",
                      "--assign-limit", "20", "--test-limit", "20", "--threads", "1",
                      "--exc-threshold", "-64.9", "--max-rate-hz", "1000",
                      "--max-retries", "0", "--max-plotted-neurons", "4",
                      "--failure-mode", mode, "--failure-after-updates", "1",
                      "--significant-update-threshold", "0.000001",
                      "--remap-method", "spread_stress"]
            with patch.object(campaign.core, "make_datasets",
                              side_effect=lambda args: (FakeMNIST(), FakeMNIST(False), list(map(str,range(10))))):
                campaign.main(common + ["--output-dir", str(whole), "--epochs", "2"])
                campaign.main(common + ["--output-dir", str(split), "--epochs", "1"])
                before = (split / "01_mnist" / "metrics.json").read_bytes()
                # Only resume target/total needed: all scientific settings are inherited.
                campaign.main(["--resume", str(split), "--epochs", "2"])
            self.assertEqual(before, (split / "01_mnist" / "metrics.json").read_bytes())
            for cycle in (1, 2):
                left, right = whole / f"{cycle:02d}_mnist", split / f"{cycle:02d}_mnist"
                for name in ("weights", "cumulative_significant_updates", "cumulative_absolute_changes",
                             "failed_synapses", "input_routes", "train_indices", "assign_indices", "test_indices"):
                    np.testing.assert_array_equal(np.load(left / f"{name}.npy"), np.load(right / f"{name}.npy"))
                lmetrics = json.loads((left / "metrics.json").read_text())
                rmetrics = json.loads((right / "metrics.json").read_text())
                self.assertEqual(lmetrics["accuracy"], rmetrics["accuracy"])
                self.assertEqual(lmetrics["theta"], rmetrics["theta"])
            self.assertEqual(len(json.loads((split / "summary.json").read_text())), 2)

    def test_two_epoch_campaign_all_modes(self):
        # Synthetic data validates the pipeline and artifacts, not MNIST accuracy.
        for mode in ("none", "lrs", "hrs", "mrs"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder) / "run"
                with patch.object(campaign.core, "make_datasets",
                                  return_value=(FakeMNIST(), FakeMNIST(False), list(map(str,range(10))))):
                    campaign.main(["--output-dir", str(root), "--epochs", "2", "--crop-size", "4",
                                   "--kernel-size", "2", "--stride", "2", "--n-filters", "2",
                                   "--time-steps", "6", "--train-limit", "20", "--assign-limit", "20",
                                   "--exc-threshold", "-64.9",
                                   "--test-limit", "20", "--threads", "1", "--max-rate-hz", "1000",
                                   "--max-retries", "0", "--max-plotted-neurons", "4",
                                   "--failure-mode", mode, "--failure-after-updates", "1",
                                   "--significant-update-threshold", "0.000001",
                                   "--remap-method", "spread_stress"])
                import json
                rows = json.loads((root / "summary.json").read_text())
                self.assertEqual(len(rows), 2)
                self.assertEqual([r["epoch"] for r in rows], [1,2])
                self.assertTrue(rows[1]["cumulative_significant_updates"] >= rows[0]["cumulative_significant_updates"])
                for epoch in (1,2):
                    stage = root / f"{epoch:02d}_mnist"
                    self.assertTrue((stage / "local_diehl_cook_conductance.pth").exists())
                    for split, ds in (("train", FakeMNIST()), ("assign", FakeMNIST()), ("test", FakeMNIST(False))):
                        indices = np.load(stage / f"{split}_indices.npy")
                        np.testing.assert_array_equal(np.bincount(ds.targets.numpy()[indices]), np.full(10,2))
                    initial = json.loads((stage / "cycle_initialization.json").read_text())
                    self.assertTrue(initial["full_snn_reset"])
                    if epoch == 2:
                        previous = json.loads((root / "01_mnist" / "cycle_initialization.json").read_text())
                        self.assertEqual(initial["initial_theta_mean"], previous["initial_theta_mean"])
                        self.assertEqual(initial["retained_significant_updates"], rows[0]["cumulative_significant_updates"])
                        self.assertEqual(initial["retained_failed_synapses"], rows[0]["cumulative_failed_synapses"])
                    counts = np.load(stage / "cumulative_significant_updates.npy")
                    mask = np.load(stage / "connection_mask.npy")
                    self.assertFalse(counts[~mask].any())
                    if mode != "none":
                        failed = np.load(stage / "failed_synapses.npy")
                        self.assertTrue(failed.any())
                        weights = np.load(stage / "weights.npy")
                        endpoint = {"lrs": 1.0, "hrs": 0.01, "mrs": 0.505}[mode]
                        self.assertTrue((weights[failed] == endpoint).all())
                        self.assertTrue((counts[failed] == 1).all())


class TestResumeMetadata(unittest.TestCase):
    def make_run(self, root, cycles=2):
        # Legacy life-cycle outputs already contain these files, no new format required.
        config = {"full_snn_reset_between_cycles": True, "epochs": cycles,
                  "train_limit": 10000, "n_filters": 100, "nu_pre": 0.012,
                  "nu_post": 0.003, "theta_scale": 0.5, "remap_method": "spread_stress"}
        (root / "config.json").write_text(json.dumps(config))
        rows = []
        for cycle in range(1, cycles + 1):
            stage = root / f"{cycle:02d}_mnist"
            stage.mkdir()
            row = {"epoch": cycle, "accuracy": 0.8, "cumulative_significant_updates": 2 * cycle,
                   "cumulative_failed_synapses": 0}
            rows.append(row)
            (stage / "metrics.json").write_text(json.dumps(row))
            (stage / "local_diehl_cook_conductance.pth").write_bytes(b"not unpickled during resume")
            for name, values in {
                "connection_mask": np.array([[True, False], [False, True]]),
                "cumulative_significant_updates": np.eye(2, dtype=np.int64) * cycle,
                "cumulative_absolute_changes": np.eye(2) * cycle * .1,
                "failed_synapses": np.zeros((2,2), dtype=bool),
            }.items():
                np.save(stage / f"{name}.npy", values)
        (root / "summary.json").write_text(json.dumps(rows))
        return config

    def test_inherits_settings_and_accepts_both_resume_forms(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            for tokens in (["--resume", folder], ["--resume", "--output-dir", folder]):
                args = campaign.parse_args(tokens + ["--epochs", "60"])
                self.assertEqual(args.epochs, 60)
                self.assertEqual(args.n_filters, 100)
                self.assertEqual(args.train_limit, 10000)
                self.assertEqual(args.nu_pre, .012)
                self.assertEqual(args.theta_scale, .5)
                self.assertEqual(args.remap_method, "spread_stress")
                self.assertEqual(args.output_dir, root.resolve())

    def test_rejects_changed_experiment_and_nonempty_fresh_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            for tokens in (["--resume", folder, "--nu-pre", "0.02"],
                           ["--resume", folder, "--n-filters", "25"],
                           ["--output-dir", folder]):
                with self.assertRaises(SystemExit):
                    campaign.parse_args(tokens)

    def test_recovers_missing_summary_row_and_identifies_partial_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            rows = json.loads((root / "summary.json").read_text())
            (root / "summary.json").write_text(json.dumps(rows[:1]))
            partial = root / "03_mnist"
            partial.mkdir()
            (partial / "cycle_initialization.json").write_text("{}")
            recovered, last, incomplete = campaign.resume_history(root)
            self.assertEqual(recovered, rows)
            self.assertEqual(last, root / "02_mnist")
            self.assertEqual(incomplete, [partial])

    def test_rejects_incomplete_committed_state(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            (root / "02_mnist" / "failed_synapses.npy").unlink()
            with self.assertRaises(ValueError):
                campaign.resume_history(root)

    def test_stop_on_failure_option_and_legacy_default(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = self.make_run(root)
            args = campaign.parse_args(["--resume", folder, "--epochs", "60"])
            self.assertFalse(args.stop_on_failure)
            args = campaign.parse_args(["--resume", folder, "--epochs", "60", "--stop-on-failure"])
            self.assertTrue(args.stop_on_failure)
            config["stop_on_failure"] = True
            (root / "config.json").write_text(json.dumps(config))
            args = campaign.parse_args(["--resume", folder, "--no-stop-on-failure"])
            self.assertFalse(args.stop_on_failure)
            with self.assertRaises(SystemExit):
                campaign.parse_args(["--resume", folder, "--stop-on-failure", "--failure-mode", "none"])

    def test_rejects_old_continuous_learning_campaign(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = self.make_run(root)
            config["full_snn_reset_between_cycles"] = False
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaises(SystemExit):
                campaign.parse_args(["--resume", folder])


if __name__ == "__main__":
    unittest.main()
