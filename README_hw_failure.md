# MNIST hardware-aware STDP failure campaigns

Copy these files into the root of your existing repository, preserving their directories:

- `network/local_DC_hw_aware.py` (hardware-aware model with physical stress and faults)
- `tests/hw_stress_core.py` (readout, evaluation and plotting helpers adapted from your supplied stress script)
- `tests/train_test_sequence_hw_aware.py` (new MNIST campaign runner)
- `tests/test_hw_failure_campaign.py` (validation)

The old multi-dataset runner and normalized model do not need to change. Keep any existing `network/__init__.py` and `tests/__init__.py` files. Add empty files with those names only if missing. Run commands from the repository root in your SpikingJelly environment.

## Launch

```bash
python -m tests.train_test_sequence_hw_aware --epochs 10 --failure-mode lrs --threads 2 --device cpu --output-dir results/hw_failure/lrs/no_remap
python -m tests.train_test_sequence_hw_aware --epochs 10 --failure-mode hrs --threads 2 --device cpu --output-dir results/hw_failure/hrs/no_remap
python -m tests.train_test_sequence_hw_aware --epochs 10 --failure-mode none --threads 2 --device cpu --output-dir results/hw_failure/none/no_remap
```

These single-line commands also work in Windows Anaconda PowerShell. Each command requires an empty output directory. Same `--seed` (default 0) gives matched initialization and sampled images across failure modes. Each epoch's training, assignment and test Poisson streams are seeded separately. Sampling and routing use independent NumPy RNGs.

Small MNIST smoke test, with an intentionally low fault threshold:

```bash
python -m tests.train_test_sequence_hw_aware --epochs 2 --train-limit 100 --assign-limit 100 --test-limit 100 --n-filters 2 --time-steps 50 --failure-mode lrs --failure-after-updates 1 --significant-update-threshold 0.000001 --max-plotted-neurons 18 --max-retries 0 --threads 2 --device cpu --output-dir results/hw_smoke_lrs
```

Use your tuned model parameters through `--w-min`, `--nu-pre`, `--nu-post`, `--theta-plus`, `--theta-scale`, `--tau`, `--tau-theta`, `--tau-trace`, `--exc-threshold`, `--inh-threshold`, `--exc` and `--local-inhibition`. Defaults match the supplied model and old campaign's operating point, including `--w-min 0.01` and evaluation `--theta-scale 0.25`.

## Sampling and loop

Default: 10 epochs. Every epoch trains once on 5,000 MNIST training images (500 per class), independently draws another 5,000 training images for soft 2-gram assignment, then draws 5,000 test images for evaluation. Each subset samples uniformly without replacement within each class and is shuffled. Draws refresh every epoch. Training and assignment sets may overlap. Test images always come from the MNIST test split.

Set `--train-limit`, `--assign-limit`, `--test-limit` to positive multiples of 10. Exact balance requires enough examples in the smallest class, so requesting all 60,000 training images or all 10,000 test images is not compatible with exact balance. Requests above the per-class capacity fail before training.

Weights, adaptive thresholds, physical counters and permanent failures persist across epochs. Each image resets membrane voltage, refractory state, spike history and STDP traces. Assignment and testing disable plasticity and freeze adaptation. Evaluation uses a scaled copy of the training theta, restores the original theta afterwards, and resets transient state. There is no weight normalization, no hard clipping, and no weight reinitialization between epochs. Soft 2-gram tables are rebuilt every epoch. The old neuron-count fallback and silent-sample retries remain (default two retries).

## Wear and permanent failure

Weights at physical connections represent `G/G_high`, bounded softly in `[w_min, 1]`. Entries outside the connection mask remain zero and are excluded from wear statistics, histograms and failure counts.

A significant update is `abs(w_after_soft_STDP - w_before) >= --significant-update-threshold`, counted once per affected physical synapse per simulation timestep (default 0.01). LTP and LTD are combined in the model's existing bounded update. This counts actual effective change rather than requested STDP amplitudes or separate programming pulses.

When a healthy physical synapse reaches `--failure-after-updates` (default 1,000), it fails immediately after that STDP update:

- `--failure-mode lrs`: permanently stuck at 1 (`G_high`).
- `--failure-mode hrs`: permanently stuck at `w_min` (`G_low`), so HRS is not necessarily zero.
- `--failure-mode none`: counts wear without creating faults.

The fault jump is excluded from wear and cumulative absolute STDP change. Failed synapses stop learning and their counters stop increasing. Their conductance still contributes to inference. Device wear and failed masks stay at the original physical slots under remapping. Checkpoints include these persistent buffers. Reconstruct the model with the saved configuration before loading its state dictionary, especially failure mode and conductance floor. Older hardware-aware checkpoints lack the new tracking buffers and require `strict=False` if imported manually.

## Optional remapping

Use `--remap-method no_remap` (default), `random` or `spread_stress`. Epoch 1 always uses identity routing, providing a matched initial stage. Later routes are absolute source-image routes, not compositions of prior routes.

`spread_stress` estimates input activity on that epoch's balanced training subset, assigns the most active source locations to the least-worn physical location groups, then assigns the most active pixels to the least-worn physical slots inside each group. Whole local receptive-field groups move together. Overlapping fields keep independent input routes. The same routes are used for training, assignment and test. Forward currents and STDP traces both use those source pixels, while wear remains indexed by physical synapses.

## Saved after each epoch

Directories `01_mnist`, `02_mnist`, etc. retain the layout used by the supplied sequence runner:

- `metrics.json`, `config.json`, `training_history.csv`
- Accuracy, balanced accuracy, macro F1, confusion, recognized pairs, fallback counts, silent samples and retries
- Mean training/test spike counts and number of active neurons per image
- Incremental/cumulative significant updates, mean/max wear, new/cumulative failures and failed fraction
- Effective cumulative absolute weight changes, timing, theta statistics and physical weight statistics
- `train_indices.npy`, `assign_indices.npy`, `test_indices.npy` (original split indices)
- Cumulative/incremental stress arrays, failed mask, physical connection mask, routing and wear references
- `local_diehl_cook_conductance.pth` with model state, original training theta, readout counts/labels, configuration and evaluation metrics
- Weight array/histogram, local weight heatmaps, stress heatmaps, failed-synapse heatmaps and confusion matrix figure

The root contains `summary.csv`, `summary.json` and `accuracy_and_failures.png`, refreshed after every completed epoch. You can interrupt a campaign and keep previously completed epochs. No resume option is included.

## Validation

```bash
python -m unittest tests.test_hw_failure_campaign -v
```

Checks cover exact balanced sampling, fresh/reproducible draws, conductance bounds, actual-change wear, fault endpoints and exact trigger count, frozen failed counters, checkpoint persistence, routing, nonplastic inference, and two-cycle synthetic campaigns for none/LRS/HRS. Synthetic checks validate behavior and artifacts, not classification performance on MNIST.

Validation in the implementation environment: all 9 unittest checks passed. Identity routing with faults disabled matched the supplied model exactly for spike output, learned weights and adaptation. A real two-epoch MNIST CPU smoke test (100 images per split per epoch, 18 neurons, accelerated LRS failures) completed and verified permanent endpoints, frozen failed counters, absence of wear outside the physical mask, and refreshed sampling.
