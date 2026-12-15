# Synaptic stress in memristive STDP networks

This repository simulates how accumulated STDP updates and permanent stuck-at conductance faults affect repeated learning on MNIST. It includes a locally connected SNN, two fully connected Diehl–Cook configurations, and three strategies for redistributing synaptic stress between training cycles.

## Install

Use Python 3.12. The reference commands use CPU execution with two PyTorch threads. Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Torchvision downloads MNIST into `datasets/` on the first run. On a machine with a cached copy, pass `--data-dir /path/to/datasets` to the launch command. For GPU execution, install a CUDA build of the same PyTorch and torchvision versions, then use `--device cuda`. Numerical reproducibility across backends, hardware and software versions is not guaranteed. The dependency pins describe the release verification environment. Historical runs did not record their dependency versions.

## Run the studies

| Preset | Hidden excitatory neurons | Plastic synapses | Fault modes | Redistribution | Seeds |
| --- | ---: | ---: | --- | --- | --- |
| `local` | 900 local | 129,600 | SSALRS, SSAHRS, SSAMRS | None | 0 |
| `fc-900` | 900 fully connected | 360,000 | SSALRS | None | 0 |
| `fc-324` | 324 fully connected | 129,600 | SSALRS | None | 0 |
| `redistribution` | 900 local | 129,600 | SSALRS, SSAHRS, SSAMRS | All three | 0 |
| `ssalrs-seeds` | 900 local | 129,600 | SSALRS | All three | 0, 1, 2, 3, 4 |

Each campaign uses 30 training cycles, a significant-update threshold of 0.005 and an endurance limit of 500 significant updates per device. The strategies are no redistribution, continuous redistribution, and redistribution until the first failure. [Protocol and preset provenance](docs/protocol.md)

```bash
# Architecture comparison under SSALRS
python -m synaptic_stress study local --modes lrs
python -m synaptic_stress study fc-900
python -m synaptic_stress study fc-324

# Local redistribution comparison under all three fault models
python -m synaptic_stress study redistribution
```

The local SSALRS baseline is also produced by `redistribution`. It can serve both analyses. Add `--dry-run` to check the resolved run commands. Add `--resume` to continue a preset and skip campaigns that already reached 30 cycles. Results go to `results/<preset>/seed_<seed>/<fault>/<strategy>/` unless `--output-dir` is set. Use one process per campaign directory.

### Run SSALRS seeds on separate computers

Choose a distinct integer seed for each computer. Each command runs the three
redistribution strategies for 30 cycles each with the 900-neuron local preset.
Use the same software environment and CPU execution settings across computers.

```bash
# Computer A
python -m synaptic_stress study ssalrs-seeds --seed 101 --resume
python -m synaptic_stress seed-export --seed 101

# Computer B
python -m synaptic_stress study ssalrs-seeds --seed 202 --resume
python -m synaptic_stress seed-export --seed 202
```

The export ZIP contains the configuration, summary, class IDs, and sample
indices for all three completed campaigns. Keep the original result folders
on the source computers if you need checkpoints or want to resume training.
The export is sufficient for the combined report.

Copy both ZIPs to the analysis computer and extract them into a common directory.

```bash
unzip ssalrs-seed-101.zip -d collected
unzip ssalrs-seed-202.zip -d collected
python -m synaptic_stress seed-report --root collected --seeds 101 202
```

You can also copy the complete `seed_N` directories, or keep separate parent
directories and repeat `--root`. The report accepts any two or more distinct
complete seeds. With no `--seeds` filter, it uses every seed in the specified
roots. It rejects duplicate seed IDs from different directories and checks
that each seed has all three strategies, all 30 cycles, and matching class and
sample records. To select a different output location, pass `--output-dir`.

Omit both `--seed` and `--seeds` from the launcher to run the original defaults
(0–4) in sequence. Use `--dry-run` to print the commands without training.
The default report root is `results/ssalrs-seeds`.

## Recreate the figures and tables

All figure outputs are PNG. The paper and seed figures are exported at 300 dpi and run on headless machines. CSVs retain the data used in the figures.

```bash
# Local redistribution, paper overview and paired accuracy differences
python -m synaptic_stress paper \
  --root results/redistribution/seed_0 \
  --output-dir results/figures/redistribution

# Architecture comparison and first/last-five-cycle table
python -m synaptic_stress paper --architecture-runs \
  results/local/seed_0/lrs/no_remap \
  results/fc-900/seed_0/lrs/no_remap \
  results/fc-324/seed_0/lrs/no_remap \
  --output-dir results/figures/architectures
```

`overview.png` shows accuracy and failed synapses on shared percentage scales. `overview_with_stress.png` adds cumulative significant updates per physical synapse. `accuracy_difference.png` uses each strategy's accuracy minus its same-cycle no-redistribution baseline, in percentage points. If an archive includes multiple campaigns for the same fault and strategy, pass repeated `--run PATH` arguments to select campaigns explicitly. For a run extended beyond the paper window, the default plots cycles 1–30. For explicitly truncated results, use `--allow-partial`. Missing cycles appear as gaps and differences are calculated only for overlapping cycles.

The seed report writes `ssalrs_seed_overview.png`, `ssalrs_seed_accuracy_difference.png` and CSVs with cycle-level and per-seed summaries. Lines show the mean across the selected seeds and shading shows ±1 sample standard deviation. Accuracy differences are calculated within each seed before aggregation. Each seed controls the initialization and the class and sample draws. A blank first-failure cycle in the CSV indicates no observed failure by cycle 30.

For the pixel activity analysis and optional campaign tools, see [Analysis and campaign utilities](docs/analysis.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `synaptic_stress/` | Simulation, campaign commands, and analysis |
| `tests/` | Regression tests |
| `docs/` | Protocol, provenance, outputs, and analysis commands |
| `datasets/` | Local dataset cache, ignored by Git |
| `results/` | Generated campaign results, checkpoints, tables, and figures, ignored by Git |

The source distribution contains the launchers and analysis code. Historical result folders, trained checkpoints, and datasets are stored separately.
