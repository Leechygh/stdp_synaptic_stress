"""Regression tests for study pairing and first-cycle recovery."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from synaptic_stress.history import resume_history
from synaptic_stress.results import check_samples, load_campaign, scientific_fields
from synaptic_stress.seed_export import export_seed
from synaptic_stress.seed_report import CYCLES, EXPECTED_CONFIG, METHODS, find_seed_dirs, load_repeats, report


class StudyReportingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def campaign(self, name, epochs=(1,), train_indices=(1, 2)):
        root = self.root / name
        root.mkdir()
        (root / "config.json").write_text(json.dumps({"dataset": "mnist"}))
        (root / "summary.json").write_text(json.dumps([
            {"epoch": cycle, "accuracy": 0.9, "failed_fraction": 0.1,
             "cumulative_mean_per_synapse": 20, "n_physical_plastic_synapses": 10,
             "cumulative_failed_synapses": 1}
            for cycle in epochs
        ]))
        stage = root / "01_mnist"
        stage.mkdir()
        (stage / "classes.json").write_text("[0,1,2,3,4]")
        np.save(stage / "train_indices.npy", train_indices)
        np.save(stage / "assign_indices.npy", (4, 5))
        np.save(stage / "test_indices.npy", (6, 7))
        return root

    def test_strict_pairing_rejects_different_sample_draws(self):
        baseline = load_campaign(self.campaign("baseline"), 1, complete=True)
        other = load_campaign(self.campaign("other", train_indices=(2, 1)), 1, complete=True)
        with self.assertRaisesRegex(ValueError, "train_indices.npy differs"):
            check_samples(baseline, other, [1], strict=True)

    def test_report_rejects_duplicate_and_missing_cycles(self):
        with self.assertRaisesRegex(ValueError, "duplicate cycle 1"):
            load_campaign(self.campaign("duplicate", epochs=(1, 1)), 1, complete=True)
        with self.assertRaisesRegex(ValueError, "missing cycles"):
            load_campaign(self.campaign("missing", epochs=(1, 3)), 3, complete=True)

    def test_first_cycle_can_be_restarted_before_any_checkpoint(self):
        partial = self.root / "01_mnist"
        partial.mkdir()
        self.assertEqual(resume_history(self.root, allow_empty=True), ([], None, [partial]))
        with self.assertRaisesRegex(ValueError, "No completed cycle"):
            resume_history(self.root)

    def test_missing_checkpoint_for_committed_cycle_is_rejected(self):
        root = self.campaign("committed")
        with self.assertRaisesRegex(ValueError, "saved state is incomplete"):
            resume_history(root, allow_empty=True)

    def make_seed(self, root, seed, gain):
        for index, method in enumerate(METHODS):
            run = root / f"seed_{seed}" / "lrs" / method
            run.mkdir(parents=True)
            config = dict.fromkeys(scientific_fields("local"), 1)
            config.update(EXPECTED_CONFIG, seed=seed, remap_method=method)
            (run / "config.json").write_text(json.dumps(config))
            rows = [
                {"epoch": cycle, "accuracy": 0.8 + index * gain, "failed_fraction": 0.0,
                 "cumulative_mean_per_synapse": cycle, "n_physical_plastic_synapses": 129600,
                 "n_output_neurons": 900, "cumulative_failed_synapses": 0}
                for cycle in CYCLES
            ]
            (run / "summary.json").write_text(json.dumps(rows))
            for cycle in CYCLES:
                stage = run / f"{cycle:02d}_mnist"
                stage.mkdir()
                (stage / "classes.json").write_text("[0,1,2,3,4]")
                for split in ("train", "assign", "test"):
                    np.save(stage / f"{split}_indices.npy", [seed, cycle])

    def test_export_and_report_two_arbitrary_seeds(self):
        collected = self.root / "collected"
        for seed, gain in ((101, 0.02), (202, 0.06)):
            source = self.root / f"source_{seed}"
            self.make_seed(source, seed, gain)
            bundle = self.root / f"seed-{seed}.zip"
            export_seed(seed, source, bundle)
            with ZipFile(bundle) as archive:
                self.assertEqual(len(archive.namelist()), 366)
                archive.extractall(collected)
        selected = find_seed_dirs([collected])
        self.assertEqual(list(selected), [101, 202])
        output = self.root / "report"
        report(load_repeats(selected), output)
        with (output / "seed_paired_statistics.csv").open(newline="") as stream:
            first = next(csv.DictReader(stream))
        self.assertEqual(first["n_seeds"], "2")
        self.assertAlmostEqual(float(first["mean_difference_pp"]), 4)
        self.assertAlmostEqual(float(first["sample_sd_pp"]), np.sqrt(8))
        self.assertEqual(len(list(output.glob("*.png"))), 2)

    def test_discovery_across_roots_and_duplicate_detection(self):
        first = self.root / "first"
        second = self.root / "second"
        (first / "seed_101").mkdir(parents=True)
        (second / "seed_202").mkdir(parents=True)
        self.assertEqual(list(find_seed_dirs([first, second], [202, 101])), [101, 202])
        with self.assertRaisesRegex(ValueError, "Missing seed directories"):
            find_seed_dirs([first, second], [101, 303])
        (second / "seed_101").mkdir()
        with self.assertRaisesRegex(ValueError, "Seed 101 appears in both"):
            find_seed_dirs([first, second])
