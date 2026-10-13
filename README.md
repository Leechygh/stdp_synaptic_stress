# KMNIST transfer protocol for synaptic-stress lifetime campaigns

## Checkpoint preparation

From your repository root:

```bash
python3 prepare_kmnist_transfer.py \
  --source results/hw_failure/lrs/no_remap_15cycles_10k_100filters_stress0005 \
  --output-dir results/kmnist_transfer/lrs_no_remap \
  --cycles 0 10 20 30 40 50 60
```

The command **does not train**: it creates independent, immutable `.npz` hardware snapshots and a summary CSV. If the campaign stores checkpoints under different folder names, adapt `load_cycle()`.

## Required integration with `tests/train_test_sequence_hw_aware.py`

The existing runner does not expose a `--dataset kmnist` or `--initial-hardware-snapshot` argument in its previously shared help output. Do not use `--resume` for this purpose: it would resume the MNIST lifecycle and could mutate the original campaign.

Add to the original runner:

- `--dataset {mnist,kmnist}` (default `mnist`), passed to the dataset constructor, preserving all preprocessing, rate coding, training, assignment, and test phases.
- `--initial-hardware-snapshot PATH`: load the `.npz` with `allow_pickle=False` **before network initialization and STDP training**, transplant the hardware state into the **existing** permanent-wear/fault objects, and do not reset it later.
- Set effective failed weights to `w_max` for LRS (`w_min` for HRS) at initialization and keep failed weights pinned throughout STDP and inference using the runner's original fault model.
- Retain native no-remap and spread-stress mapping logic. A physical hardware snapshot is not necessarily identical to logical synapse assignments after remapping: restore `input_routes`, `field_assignment`, and other remapping metadata if used by the implementation.
- Enforce that the synapse count and connection mask are identical to the snapshot before training.
- Run exactly **one** cycle of train/assign/test (10k / 5k / 5k) per snapshot.
- Never write results back to the original MNIST campaign.

### Suggested native invocation *after* the runner has been extended

```bash
for cycle in 0 10 20 30 40 50 60; do
  printf -v id '%03d' "$cycle"
  python3 -m tests.train_test_sequence_hw_aware \
    --dataset kmnist \
    --initial-hardware-snapshot "results/kmnist_transfer/lrs_no_remap/cycle_${id}/hardware_snapshot.npz" \
    --epochs 1 --train-limit 10000 --assign-limit 5000 --test-limit 5000 \
    --threads 2 --device cpu \
    --output-dir "results/kmnist_transfer/lrs_no_remap/cycle_${id}/kmnist_run"
done
```

**This example is not executable until the two new CLI arguments and restore logic have been implemented in the runner.** Native configuration inheritance from `source_config.json` also needs to be added or explicitly provided to avoid accidentally running different SNN parameters.

## Fair comparison

- Keep the KMNIST train / assignment / test indices fixed across checkpoints, and make assignment and evaluation non-overlapping.
- Record inherited failures, additional failures, total failures, and accuracy separately.
- Save an independent output directory for every source checkpoint.
- Cycle 0 is a synthesized healthy baseline, not a saved trained model.
- Compare both no-remap and spread-stress using *the same methodology*, taking care to restore physical-to-logical remapping metadata where appropriate.
- Do not import MNIST readout labels, feature weights, adaptive thresholds, or other learned SNN state. Only physical wear/failures and required mapping metadata transfer.
