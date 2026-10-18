# Synaptic stress: repository layout and reproducible reporting

This is a **conservative organization-only update**. The numerical model, STDP, remapping, evaluation, cycle-resume logic, scientific defaults, and saved checkpoint formats have not been edited. This archive contains neither datasets nor results.

## Directory layout

- `network/`: original hardware-aware and local Diehl & Cook implementations (unchanged).
- `remapping/`: original remapping implementation (unchanged).
- `tests/train_test_sequence_hw_aware.py`: original life-cycle command (unchanged).
- `tests/run_emnist_letters_transfer.py`: original transfer command (unchanged).
- `tests/hw_stress_core.py`: shared original training/evaluation operations (unchanged).
- `tests/test_*.py`: original unit tests (unchanged).
- `scripts/`: organized plotting, snapshot, branching, baseline, and report tools.
- Root-level `plot_*.py`, `prepare_*.py`, `branch_lrs_to_hrs.py`, `run_random_weight_baselines.py`: compatibility launchers; old commands continue to work.
- `report_all.py`: single entry point for reproducible report creation.

## Installation without losing experiments

1. **Back up your existing repository**. Do not delete `results/`, `datasets/` or original checkpoints.
2. Extract this ZIP into a **new sibling directory** (e.g. `stdp_clean`) rather than over-writing your production checkout immediately.
3. Make the historical results visible from `stdp_clean/results` using a symlink or a `--results` path. Example:

   ```bash
   ln -s ../stdp_synaptic_stress/results results
   ```

   Replace paths based on your actual folder layout. The report writes **outside `results/`** by default.
4. Run the existing tests and compare output of the original and reorganized CLI `--help` invocations.

## Produce the full 4+4 run report

From repository root:

```bash
python3 report_all.py \
  --results results \
  --output-dir reports/failure_60_cycles \
  --heatmaps \
  --location 4
```

Without `--heatmaps`, all statistics and accuracy/failure/stress figures are still generated and execute substantially faster.

**Expected original run locations** (names can be `*_15cycles_*` for historical LRS and `*_60cycles_*` for HRS):

```text
results/hw_failure/lrs/no_remap_15cycles_10k_100filters_stress0005
results/hw_failure/lrs/spread_stress_15cycles_10k_100filters_stress0005
results/hw_failure/hrs/no_remap_60cycles_10k_100filters_stress0005
results/hw_failure/hrs/spread_stress_60cycles_10k_100filters_stress0005
results/emnist_letters_transfer/eval_no_remap
results/emnist_letters_transfer/eval_spread_stress
results/emnist_letters_transfer/eval_hrs_no_remap
results/emnist_letters_transfer/eval_hrs_spread_stress
```

All eight must be present and complete by default. `--allow-incomplete` can be used for an in-progress or missing EMNIST campaign.

### Outputs

- `mnist_four_methods_accuracy.png` and `emnist_four_methods_accuracy.png`
- `mnist_accuracy_vs_failures.png` and `emnist_accuracy_vs_failures.png`
- Per dataset, separate LRS, HRS, no-remap, spread-stress comparisons
- MNIST versus EMNIST per fault mode and remapping method (4 figures)
- `mnist_failure_percent.png`, `mnist_cumulative_stress.png`
- `emnist_new_failures.png`, `emnist_stdp_updates.png`
- `heatmaps/lrs/` and `heatmaps/hrs/`: 7 paired EMNIST physical weight-heatmap figures per mode when requested
- `combined_metrics.csv` with the exact plotted metrics per cycle
- `input_manifest.json` with SHA-256 hashes of parsed configuration and metrics JSON files (not weight/large NPY arrays)

**Axes:** MNIST curves use the saved cycle numbers 1–60; EMNIST curves use *inherited MNIST aging checkpoints* 0,10,...60, not EMNIST training epochs. EMNIST failure-x plots use *inherited* failures, while MNIST plots use failures *after that MNIST cycle*.

**Key scientific limitation:** a point from a single seed/cycle is not a confidence interval. Wear counts represent thresholded effective STDP updates, not measured memristor program pulses.

## Existing commands remain available

```bash
python3 -m tests.train_test_sequence_hw_aware --help
python3 -m tests.run_emnist_letters_transfer --help
python3 prepare_hardware_snapshots.py --help
python3 plot_hrs_emnist_comparison.py --help
python3 plot_emnist_lrs_weight_heatmaps.py --help
python3 report_all.py --help
```

The compatibility launchers execute the old programs from their `scripts/` locations; plotting CLI arguments are unchanged. All numeric train/evaluate sources are identical to the uploaded archive.

## Testing and provenance

```bash
python3 -m compileall -q .
python3 -m unittest tests.test_hw_failure_campaign tests.test_stress_estimation -v
```

We ran syntax compilation and exercised the new reporting command against a synthetic eight-run results fixture. A complete numerical regression of 60 cycles was **not** performed here because real datasets/checkpoints were not supplied with the archive. Validate a smoke experiment and compare your actual results before switching your production checkout.
