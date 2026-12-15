# Analysis and campaign utilities

## Pixel activity and synaptic stress

Calculate the expected input spike count from the training indices and the configured Poisson rates. Attribute new significant updates to the source pixel actually routed to each physical synapse. The default plots use mean updates per routed synapse, which accounts for variation in local receptive-field coverage.

```bash
for run in \
  results/local/seed_0/lrs/no_remap \
  results/fc-900/seed_0/lrs/no_remap \
  results/fc-324/seed_0/lrs/no_remap
do
  python -m synaptic_stress pixel-correlation "$run" "$run/config.json" --epochs 30
done

python -m synaptic_stress pixel-plots \
  --run "Local (900)" results/local/seed_0/lrs/no_remap \
  --run "Fully connected (900)" results/fc-900/seed_0/lrs/no_remap \
  --run "Fully connected (324)" results/fc-324/seed_0/lrs/no_remap \
  --out results/figures/pixel-activity
```

Use `pixel-correlation --data-dir PATH` to relocate the saved dataset cache. Correlation CSVs include Pearson and Spearman coefficients for both total updates per pixel and mean updates per routed synapse. `pixel-plots` defaults to Spearman. Use `--correlations both` to show both coefficients, `--stress total` for total updates, or `--cycles N ...` to select pixel map and scatter panels. Correlations of constant inputs are undefined and leave gaps in the series.

## Individual campaigns and diagnostics

```bash
python -m synaptic_stress run --help
python -m synaptic_stress suite --help
python -m synaptic_stress run --resume results/local/seed_0/lrs/no_remap --epochs 30
python -m synaptic_stress summarize results/local/seed_0/lrs/no_remap
python -m synaptic_stress report \
  --runs results/redistribution/seed_0/lrs \
  --output-dir results/figures/lrs-diagnostics --through-cycle 30
```

`run` exposes the original single-campaign parameters. `suite` runs an explicit Cartesian product. Pass suite options before `--` and campaign options after it. The original `random` routing method and fault-free control (`--failure-mode none`) remain available through these commands. The paper study presets use the three named redistribution strategies.

Image inputs support MNIST and KMNIST. For `--dataset nmnist`, supply the original `Train.zip` and `Test.zip`, or the extracted `Train/` and `Test/` directories, under `--data-dir`. N-MNIST uses binary event bins, the specified time window and crop, and merged, ON-only or OFF-only polarity.

## Branches, checkpoints, and readouts

`branch` copies a verified fault-free LRS prefix for a future HRS run. `branch-stop-remap` copies a verified fault-free continuous-redistribution prefix for a subsequent redistribution-until-failure run. For example:

```bash
python -m synaptic_stress branch-stop-remap \
  --source results/redistribution/seed_0/lrs/spread_stress \
  --destination results/branches/ssalrs-until-failure --target-cycles 30
python -m synaptic_stress run --resume results/branches/ssalrs-until-failure --epochs 30
```

A branch built from just a single saved cycle has truncated history. Preserve its provenance file and specify `--allow-partial` when plotting its available cycles. `snapshots` exports saved wear states. `evaluate-readouts` evaluates the four existing hard/soft pair and neuron voting variants from one trained checkpoint.

```bash
python -m synaptic_stress branch --help
python -m synaptic_stress snapshots --help
python -m synaptic_stress evaluate-readouts --help
```

For a PowerShell inference-only sweep of the adaptive threshold scale, use
`scripts/run_theta_sweep.ps1 -Checkpoint PATH -DataDir datasets`. The script
rebuilds the assignment tables at each scale and writes its summary to CSV.
