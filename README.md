# Synaptic stress and hardware failure

A compact runner for independent train → assign → test cycles with the existing
local or fully connected, soft-bounded Diehl–Cook SNN. Supports MNIST, N-MNIST and KMNIST.
All executable code lives in `synaptic_stress/`; `tests/` contains regression tests.
EMNIST support and its dedicated transfer/plot scripts have been removed.

## 1. Install and check

Use Python 3.10 or newer. From this folder, in your existing Anaconda environment:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m synaptic_stress --help
```

The tests use small synthetic images/events and do not download datasets.
Commands below are single lines, usable in PowerShell or Linux. CPU with two
threads is the default. Training, assignment, testing and routing estimation have
tqdm progress bars. Large experiments run on your machine; the included tests do
not establish real-dataset accuracy or endurance.

## Fully connected Diehl and Cook baseline

Select `--architecture diehl_cook --n-hidden 400`. The existing local model
remains the default (`--architecture local`). With the default 20×20 crop, the
new architecture has **400 inputs → 400 excitatory hidden neurons**, hence
**160,000 plastic physical synapses**, plus the existing paired inhibitory neurons.
`--n-hidden` defaults to 400; `--kernel-size`, `--stride`, and `--n-filters` do
not determine the fully connected topology. Input cropping/encoding is unchanged.

This is a connectivity baseline using this repository's dynamics, not an exact
reproduction of the original Diehl–Cook paper. All hidden neurons now share one
WTA/inhibition group (at most one excitatory winner per simulation timestep),
instead of separate spatial groups. Neuron equations, paired inhibition strengths,
adaptive thresholds, asymmetric past-trace STDP, initialization distribution,
soft conductance bounds, failure counting and soft 2-gram readout are shared with
the local model. **No neuron-level weight-sum normalization is added.**
Learning-rate defaults are unchanged; pass the same parameters as your local run.

### Individual-synapse routing

The existing `--remap-method` names automatically select the fully connected versions:

| Method | Fully connected behavior |
| --- | --- |
| `no_remap` | Identity input-to-device routing. |
| `random` | Independent random permutation of input sources for each hidden neuron. |
| `spread_stress` | For each hidden neuron, assign highest-activity inputs to its least-worn physical synapses. |
| `spread_until_failure` | Spread while fault-free; return to identity routing in cycles after the first cycle containing a failure, matching the existing policy. |

Each row remains a permutation of **all** inputs: every neuron receives every
input exactly once. Swaps are independent across neurons, rather than shared
across a receptive-field group. Postsynaptic destinations are fixed. Device wear,
absolute-change counters, stuck flags and stuck conductances never move with input
sources. Failed devices remain connected and are not repaired or bypassed.

Routing changes only at cycle boundaries, after the existing full learning reset.
Cycle 1 uses identity routing for all strategies. Healthy weights are freshly
initialized each cycle; learned weights are not transported to preserve a trained
function. The spreading heuristic uses mean training-input activity and each
physical synapse's cumulative significant-update count, with stable tie ordering.
Input activity is a proxy for future STDP wear, not a guarantee of equal wear.
Remapping/reset programming costs remain excluded from the wear metric.

Fully connected cycles save `input_routes.npy` and `reference_synapse_wear.npy`
with shape `[n_hidden, crop_size**2]`, plus `estimated_input_activity.npy`.
Weight/wear heatmaps show **physical slots**, not the remapped logical input image.
Architecture and hidden size are saved in configs and inherited on resume.
Old configs without an architecture field remain local. The existing checkpoint
filename `local_diehl_cook_conductance.pth` is retained for tool compatibility;
its config identifies the actual model. Branch and snapshot tools remain usable.

### Matched 30-cycle MNIST example

This runs no-remapping and per-synapse spreading for all three failure modes,
using the same asymmetric learning rates and time constants as the local stress
campaign. Use identical seeds and dataset settings for matched sampled subsets.

```sh
python3 -m synaptic_stress suite --output-dir stress_5class/diehl_cook --modes lrs hrs mrs --methods no_remap spread_stress --seeds 0 -- --architecture diehl_cook --n-hidden 400 --dataset mnist --classes-per-cycle 5 --epochs 30 --train-limit 10000 --assign-limit 5000 --test-limit 5000 --crop-size 20 --time-steps 250 --max-rate-hz 60 --nu-pre 0.012 --nu-post 0.003 --theta-plus 0.035 --tau 20 --tau-theta 1000000 --theta-scale 0.5 --significant-update-threshold 0.005 --failure-after-updates 500
```

To launch one run, use `run` with these same parameters and select
`--failure-mode hrs --remap-method spread_stress --output-dir YOUR_NEW_DIRECTORY`.
To extend an existing fully connected run:

```sh
python3 -m synaptic_stress run --resume stress_5class/diehl_cook/seed_0/hrs/spread_stress --epochs 60
```

The fan-in, total synapse count and competition group differ from the local
architecture, so accuracy, activity and failure fractions must be measured anew.
No real-dataset accuracy or lifetime improvement is claimed by this addition.

## 2. Data and input semantics

**MNIST/KMNIST:** `--dataset mnist` or `--dataset kmnist`; torchvision downloads
them into `--data-dir`. Images are center-cropped and Poisson encoded, as before.

**N-MNIST:** `--dataset nmnist`. Provide the original `Train.zip` and `Test.zip`
inside `--data-dir`, or extracted `Train/0/*.bin` through `Train/9/*.bin` and
`Test/0/*.bin` through `Test/9/*.bin`. Extracted folders take precedence. No manual
conversion is needed. The reader loads samples lazily; the dataset is not held
in RAM. Archives are read without extracting them.

N-MNIST uses actual events, not Poisson encoding:

- 1 ms simulation bins; `--time-steps 105` covers 105 ms.
- `--event-start-ms 0` starts at recording time zero. A different start selects
  another temporal window; timestamps are not shifted to the first event.
- Center crop from the 34×34 sensor to `--crop-size` (default 20).
- `--polarity merged` combines ON/OFF into one input plane. Use `on` or `off` for
  a single polarity. **Separate ON/OFF channels are not implemented.** This
  preserves the existing model's 2D connectivity and physical synapse count.
- Multiple events at one pixel in one bin become one binary spike.
- `--max-rate-hz` and silent-sample retries apply only to image datasets.
  Event inputs are evaluated once, without replay retries.

This is the hardware-aware local Diehl–Cook model fed with events, not the
shared-weight Iyer–Basu or PCL implementation from another repository. Its
N-MNIST hyperparameters need empirical validation. File format reference:
[Garrick Orchard, N-MNIST](https://sites.google.com/site/garrickorchard/datasets/n-mnist).

## 3. Five random classes per cycle

Add `--classes-per-cycle 5`. For each cycle, five distinct original digits are
selected uniformly without replacement; the same five are used for train,
assignment and test. The default `--class-policy per-cycle` makes a new random
draw each cycle (a draw may naturally repeat). `--class-policy fixed` selects
five once for the whole campaign. Both policies are deterministic from `--seed`.
The same seed gives the same class/sample draws across failure/remapping methods,
and resuming reproduces the uninterrupted schedule.

The limits are **total samples**, not samples per class. Smaller subsets are
exactly balanced and drawn without replacement. Train and assignment subsets
come from the training split and may overlap; test samples come only from the
test split. Each cycle stores original dataset indices plus `classes.json`.
Internally, the selected original digits map to readout labels 0–4; confusion
matrices, balanced accuracy and macro-F1 use only these five classes.

**Use `--test-limit 4000` for five classes.** A balanced 5,000-sample subset is
usually impossible because several test classes have fewer than 1,000 samples.
Oversized requests fail before training and report the maximum balanced size.
A request for exactly all available examples in the selected classes instead
keeps their natural frequencies. No oversampling or train/test mixing occurs.
For ten classes, use `--classes-per-cycle 10` (default).

## 4. Run one campaign

N-MNIST, five fresh classes per cycle, 10 cycles, 5k train / 5k assign / 4k test:

```sh
python -m synaptic_stress run --dataset nmnist --data-dir dataset --classes-per-cycle 5 --class-policy per-cycle --epochs 10 --train-limit 5000 --assign-limit 5000 --test-limit 4000 --crop-size 20 --kernel-size 12 --stride 4 --n-filters 100 --time-steps 105 --polarity merged --nu-pre 0.012 --nu-post 0.003 --theta-scale 0.5 --significant-update-threshold 0.005 --failure-after-updates 1000 --failure-mode lrs --remap-method no_remap --threads 2 --device cpu --output-dir results/nmnist_5class_lrs
```

For the previous rate-coded MNIST setup with all ten digits:

```sh
python -m synaptic_stress run --dataset mnist --data-dir datasets --epochs 15 --train-limit 10000 --assign-limit 5000 --test-limit 5000 --crop-size 20 --kernel-size 12 --stride 4 --n-filters 100 --time-steps 250 --max-rate-hz 60 --nu-pre 0.012 --nu-post 0.003 --theta-scale 0.5 --significant-update-threshold 0.005 --failure-after-updates 1000 --failure-mode lrs --remap-method no_remap --output-dir results/mnist_lrs
```

The examples explicitly set the experiment parameters. Bare CLI defaults retain
the old runner's settings: 25 filters, νpre=0.0001, νpost=0.01, evaluation theta
scale 0.25 and significant-update threshold 0.01. Do not omit the explicit flags
if you intend to reproduce your 100-filter, 0.005-threshold experiments.

For a quick real-data pipeline check, use two cycles, five samples per split,
two filters, and a separate output directory. This checks execution, not accuracy.
Use `--train-only` to skip readout assignment and testing.

## 5. Launch all hardware-failure comparisons

The suite runs the Cartesian product of **none / LRS / HRS** and
**no_remap / random / spread_stress**: nine campaigns per seed. They run
sequentially to avoid CPU oversubscription. The no-failure controls still track
wear and apply the requested routing method. All conditions start from the same
initialization and use matched class/sample draws.

```sh
python -m synaptic_stress suite --output-dir results/nmnist_suite --seeds 0 -- --dataset nmnist --data-dir dataset --classes-per-cycle 5 --epochs 15 --train-limit 5000 --assign-limit 5000 --test-limit 4000 --n-filters 100 --time-steps 105 --nu-pre 0.012 --nu-post 0.003 --theta-scale 0.5 --significant-update-threshold 0.005 --failure-after-updates 1000 --threads 2
```

Suite options go before `--`; campaign options go after it. Add `--dry-run`
before `--` to print commands without training. For fewer conditions, put
`--modes lrs hrs --methods no_remap spread_stress` before `--`. Use
`--seeds 0 1 2` for independent repetitions. No run directory is overwritten.
A failed job stops the suite with an error rather than silently skipping it.

For MNIST, change `--dataset nmnist` to `mnist`, use `--time-steps 250`, and point
`--data-dir` to the image dataset directory. Five-class sampling works there too.

## 6. Resume or stop at first failure

`--epochs` is the **total target**, not an additional number of cycles:

```sh
python -m synaptic_stress run --resume results/nmnist_5class_lrs --epochs 30
```

Saved scientific settings are inherited and cannot be changed on resume.
Runtime options such as threads/device/data location can change. Resume restores
only physical wear/faults and rebuilds the SNN, as in the original lifecycle
runner. Completed cycles remain intact; an interrupted final cycle is archived
and restarted from the preceding completed state. At least one completed cycle
is required; a run interrupted before its first checkpoint should be relaunched
in a fresh output directory.

For a suite, repeat its command with `--resume` before `--` and the desired total
`--epochs` after `--`. Completed campaigns are skipped; unfinished campaigns are
continued, and missing campaigns are started. Keep the same scientific settings.

Add `--stop-on-failure` to finish and save the first cycle containing failures,
then stop. This requires LRS/HRS; for a suite exclude `none` using `--modes lrs hrs`.
To continue degradation afterward:

```sh
python -m synaptic_stress run --resume results/nmnist_5class_lrs --epochs 30 --no-stop-on-failure
```

## 7. Reports and outputs

```sh
python -m synaptic_stress report --runs results/nmnist_suite --output-dir results/comparison
```

Produces `comparison.png` (accuracy, failure fraction, mean wear),
`stress_histograms.png` (physical synapses only), and `comparison.csv`.
Pass several roots to `--runs`; optionally restrict to `--through-cycle 15`.
The command also reads legacy MNIST lifecycle outputs.

Each campaign contains `config.json`, `summary.json`, `summary.csv`, and cycle
folders such as `01_nmnist/`. Each cycle includes:

- `classes.json`, train/assign/test index arrays, configuration and metrics;
- trained checkpoint, actual weights, connectivity and routing arrays;
- cumulative/incremental significant updates, absolute changes and failure mask;
- weight/stress heatmaps, histograms and the five- or ten-class confusion matrix;
- `cycle_initialization.json`, recording the full reset and retained wear.

N-MNIST additionally saves a filename manifest and checks it on resume. Keep data
contents unchanged; the manifest checks file ordering/names, not content hashes.
Large dense arrays and diagnostic figures can consume substantial disk space.
`--max-plotted-neurons 100` limits figure panels without changing training.

Optional utilities retained from the original repository:

```sh
python -m synaptic_stress snapshots --source results/nmnist_5class_lrs --output-dir results/snapshots --cycles 0 5 10 --failure-mode lrs
python -m synaptic_stress branch --source results/nmnist_5class_lrs --destination results/nmnist_5class_hrs_branch --through-cycle 5 --target-cycles 30
python -m synaptic_stress run --resume results/nmnist_5class_hrs_branch --epochs 30
```

Branching is allowed only for a fully fault-free LRS prefix. It copies physical
history and changes future failure mode to HRS; prefix records remain historical
LRS records. Snapshot export alone does not train or evaluate a network.

## 8. Scientific behavior preserved

Each cycle reinitializes healthy weights, adaptive thresholds and transient
states, and rebuilds the readout. Only physical significant-update counters,
cumulative absolute weight changes and permanent failures persist. The same
initialization seed is reused each cycle. STDP uses soft-bounded conductances
in `[w_min, 1]`, with no weight normalization. The model has independent local
weights, not shared convolutional weights.

A significant update means effective `abs(delta_weight) >= threshold` in one
simulation step, before the fault jump. At the configured count, LRS pins the
synapse to 1; HRS pins it to `w_min`. Failed devices stop updating. Fault jumps and
reset/reinitialization programming are excluded from wear: these are algorithmic
stress counts, not calibrated physical programming-pulse endurance.

Remapping moves input routes, not physical wear arrays. Cycle one always uses
identity routing. Later cycles use identity, random field/slot permutations, or
activity-to-low-wear placement. Assignment and evaluation do not update weights
or wear; adaptive theta is frozen and scaled for both, then restored.

Changing the five-class task changes task difficulty too. Compare matched seeds
and class schedules against no-failure controls rather than attributing every
cycle-to-cycle accuracy change to hardware failures.

## 9. Repository layout and migration

| Path | Purpose |
|---|---|
| `synaptic_stress/model.py` | Original hardware-aware SNN and STDP/fault dynamics |
| `synaptic_stress/data.py` | Datasets, event decoding and balanced class sampling |
| `synaptic_stress/core.py` | Training, readout, evaluation and per-cycle figures |
| `synaptic_stress/campaign.py` | Lifecycle orchestration, state and resume |
| `synaptic_stress/suite.py` | Matched multi-condition launch |
| `synaptic_stress/report.py` | Combined reports |
| `synaptic_stress/branch.py`, `snapshots.py` | Physical-history utilities |
| `tests/` | Synthetic regression and integration tests |

The old `tests.train_test_sequence_hw_aware` command is now
`python -m synaptic_stress run`. Generic comparison scripts are consolidated into
`report`. Duplicate root wrappers, legacy normalized-model runners, EMNIST
transfers/baselines/figures and duplicate snapshot preparation are removed.
Existing independent-training MNIST lifecycle results can still be resumed;
continuous-learning runs cannot. Existing result directories need not be moved.

Unzip into a clean code directory and point it to your existing data/results.
Overlaying this archive on the old tree would leave obsolete files behind.

## Midpoint stuck failure (MRS)

`--failure-mode mrs` freezes each failed physical synapse at
`(w_min + w_max) / 2`. With the experiment bounds `[0.01, 1]`, this is **0.505**.
This follows the arithmetic midpoint of the synaptic weight / normalized
conductance, not the arithmetic midpoint of electrical resistance.

Failure triggers at the same significant-update count as LRS/HRS. Failed weights
remain pinned during learning, inference, input remapping, full lifecycle resets
and resume. Their wear counters stop increasing. The failure jump remains
excluded from the significant-update and cumulative absolute-change counters.

Start fresh MRS campaigns; do not resume an LRS/HRS campaign as MRS. From the
repository root, run these in separate terminals (or tmux sessions on SSH):

```bash
bash run_mrs_30.sh no_remap
bash run_mrs_30.sh spread_stress
```

The launcher uses MNIST, five random classes per cycle, seed 0, 30 cycles,
10k train / 5k assign / 4k test, 100 filters, 20-pixel crop, kernel 12, stride 4,
250 time steps, 60 Hz, nu_pre=0.012, nu_post=0.003, evaluation theta scale 0.5,
w_min=0.01, significant-update threshold 0.005 and failure after 500 significant
updates. CPU, two threads. Other defaults match the previous LRS/HRS commands.
Output is `stress_5class/mrs/mnist_5class_mrs500_<method>_30cycles`.

Continue an interrupted campaign with its existing output directory:

```bash
python -m synaptic_stress run --resume stress_5class/mrs/mnist_5class_mrs500_no_remap_30cycles --epochs 30 --no-stop-on-failure
```

Generic `report` and `snapshots --failure-mode mrs` support the new mode.
The suite accepts `--modes mrs`; its default modes remain none/LRS/HRS.
The separately distributed `plot_all_stress_results.py` targets HRS/LRS only;
use the generic report to include MRS:

```bash
python -m synaptic_stress report --runs stress_5class/mrs --output-dir stress_5class/mrs/comparison
```

## Spread stress until the first failure

`--remap-method spread_until_failure` uses identity routing in cycle 1,
`spread_stress` in subsequent fault-free cycles, and permanently switches to
`no_remap` (identity routing) starting with the cycle **after the first failure**.
The first failure cycle completes with its existing routing: this repository
only changes routing at cycle boundaries, never during training.

This is an independent-life-cycle experiment. Each cycle resets healthy weights,
adaptation and readout; physical wear and permanent failures persist. Stopping
remapping means returning to identity routing, **not freezing the last permutation**.
There is no mid-cycle checkpoint resume. Thus the experiment measures the effect
of the inherited physical wear distribution, not continued learning of a trained
weight matrix. An improvement for LRS/MRS is a hypothesis to test.

### Reuse existing spread-stress runs

Run from the repository root. Replace `SOURCE_LRS` and `SOURCE_MRS` below with
your actual spread-stress run directories (each contains `config.json` and
`summary.json`). The destination must not exist. The commands inherit all source
settings, including class selection, seeds, STDP rates, thresholds and sample sizes.
`--target-cycles 30` is the total number of cycles, including the copied prefix.

```bash
python3 -m synaptic_stress branch-stop-remap \
  --source SOURCE_LRS \
  --destination stress_5class/lrs/spread_until_failure \
  --target-cycles 30
python3 -m synaptic_stress run \
  --resume stress_5class/lrs/spread_until_failure --epochs 30 --threads 2 --device cpu

python3 -m synaptic_stress branch-stop-remap \
  --source SOURCE_MRS \
  --destination stress_5class/mrs/spread_until_failure \
  --target-cycles 30
python3 -m synaptic_stress run \
  --resume stress_5class/mrs/spread_until_failure --epochs 30 --threads 2 --device cpu
```

The branch command automatically copies through the first cycle with failures.
That cycle is identical under both strategies, so it can be reused too. Later
source cycles are excluded because they remapped again. If no failures are saved,
it copies all completed cycles and continues spread stress until a failure occurs.
Use `--through-cycle N` to choose an earlier prefix if desired; a prefix after the
first failure is rejected. The target must exceed the inherited prefix length.
Original results are unchanged. Prefix metrics remain historical records.

For a fresh run, use your normal `run` command with
`--remap-method spread_until_failure` and a new output directory. Do not use
`--stop-on-failure` if you want to study degradation after the switch.
Each new cycle writes `remap_policy.json` and prints the strategy, effective
routing and number of inherited failures. The effective method is also recorded
in cycle metrics. Resume infers the stopped state from the permanent failure mask.

Compare the original no-remap, continuous spread-stress and hybrid runs:

```bash
python3 -m synaptic_stress report \
  --runs SOURCE_NO_REMAP SOURCE_SPREAD stress_5class/lrs/spread_until_failure \
  --output-dir stress_5class/lrs/hybrid_comparison --through-cycle 30
```

Repeat for MRS. Outputs are PNG plots plus a combined CSV. Use the same source
seeds/configuration and cycle range for all three strategies.

Regression tests (no dataset or PyTorch needed):
`python3 -m unittest tests.test_stop_remap -v`.

### Branch from just the last fault-free cycle folder (limited disk space)

You can pass a single saved cycle folder directly to `--source`. No parent
`summary.json`, root `config.json`, or earlier cycle folders are needed for MNIST.
The cycle folder must contain its own `config.json`, `metrics.json`,
`local_diehl_cook_conductance.pth`, `connection_mask.npy`, `failed_synapses.npy`,
`cumulative_significant_updates.npy`, and `cumulative_absolute_changes.npy`.
Only these files are copied into the new branch; diagnostic plots are omitted.
The original folder is left intact.

Example if your last fault-free checkpoint is cycle 12:

```bash
python3 -m synaptic_stress branch-stop-remap \
  --source stress_5class/lrs/spread_stress/12_mnist \
  --destination stress_5class/lrs/spread_until_failure \
  --target-cycles 30
python3 -m synaptic_stress run \
  --resume stress_5class/lrs/spread_until_failure \
  --epochs 30 --threads 2 --device cpu
```

Replace the source with your actual saved folder; its name can differ because
its cycle number is read from the metadata. This example trains cycles 13–30,
using their original cycle-dependent seeds and class/sample selection. It keeps
spreading stress until the first failure cycle completes, then uses identity
routing. Subsequent resumes also retain the original cycle numbering. Plots begin
at the imported cycle; missing earlier results are not fabricated.

Single-folder imports must be fault-free: one failed checkpoint alone cannot
establish whether previous cycles had already failed and remapped again.
For N-MNIST only, also retain the original `dataset_manifest.json` inside or beside
the cycle folder to verify event-file ordering. If the dataset location differs
on the SSH machine, pass `--data-dir YOUR_DATASET_PATH` to `run --resume`.

## Evaluate soft neuron voting without retraining

Use the saved assignment counts to compare soft **1-gram** (neuron spike-count
voting) with the existing soft 2-gram classifier on identical test spike sequences:

```powershell
python -m synaptic_stress evaluate-readouts `
  --checkpoint results/diehl_cook_baseline_10k/01_mnist `
  --data-dir datasets
```

The checkpoint argument accepts a completed cycle directory or its `.pth` file.
The directory must also contain the original `test_indices.npy`. Use only trusted
checkpoints: PyTorch loads the Python/NumPy objects saved by this repo.
The optional `--data-dir` relocates the original dataset. Omit it to retain the
saved location. Local and fully connected architectures are supported.

For neuron i and class c, `p(c|i) = assignment_spikes[i,c] / sum_c assignment_spikes[i,c]`.
Every test spike from neuron i adds `p(c|i)` to class c's score; repeated spikes
count repeatedly. Neurons with no assignment spikes cast no votes. There is no
hard neuron-label assignment and no class population normalization.

No training or reassignment is performed. This command reuses saved neuron/pair
counts, physical routes, test indices, evaluation theta scale, and test RNG seed.
Theta is frozen; both classifiers receive the very same spike sequence and retries.
Reproduction of the original Poisson sequences assumes the same software/device
and original dataset. Changing theta would require rebuilding assignment tables,
so this command deliberately provides no theta-scale override.

Results go in `CYCLE/readout_comparison/`:

- `metrics.json`: both accuracies and per-class silence/no-vote diagnostics.
- `soft_1gram_confusion.png` and `soft_2gram_confusion.png`, plus `.npy` matrices.
- `predictions.csv`: paired predictions, spike counts, retries and no-decision flags.

Legacy accuracy uses the existing zero-vote argmax behavior (first selected class,
usually 0). Separate metrics count all no-decision samples as wrong and report
accuracy on samples with votes. This prevents silence from being hidden by an
arbitrary class-0 prediction. Existing training results are untouched; use a new
`--output-dir` if the default comparison directory already contains results.
