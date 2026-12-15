# Experimental protocol

## Model and sampling

Each cycle selects five MNIST digits using the campaign seed and cycle number. All strategies with the same seed use the same per-cycle class and sample selections. Training draws 10,000 images and assignment draws 5,000 images independently from the MNIST training split. The two subsets can overlap. Testing draws 4,000 held-out images from the official test split. Each of the three subsets is balanced over the five digits. Images are center-cropped to 20 × 20 pixels and Poisson-encoded in 1 ms bins for 250 ms, with a maximum rate of 60 Hz.

The local network has a 12 × 12 receptive field at each of nine locations on a stride-4 grid. Each location has 100 excitatory neurons with paired inhibitory neurons and group-wise competition. The fully connected configurations connect each of the 400 inputs to every hidden excitatory neuron and use global competition. Hidden excitatory neurons use an adaptive LIF model. Plastic conductances use soft-bounded STDP over [0.01, 1], initialized uniformly over the lowest 20% of the window, without weight-sum normalization.

| Setting | Local 900 | Fully connected 900 | Fully connected 324 |
| --- | ---: | ---: | ---: |
| STDP `nu_pre` | 0.012 | 0.012 | 0.012 |
| STDP `nu_post` | 0.003 | 0.003 | 0.003 |
| Trace decay (ms) | 20 | 20 | 20 |
| Excitatory membrane time constant (ms, `--tau`) | 100 | 20 | 20 |
| Adaptive threshold increment (`--theta-plus`) | 0.05 | 0.1 | 0.035 |
| Adaptive threshold decay (ms) | 10,000,000 | 1,000,000 | 1,000,000 |
| Adaptive offset scale at assignment and test | 0.5 | 0.75 | 0.5 |

Assignment and testing freeze plasticity and adaptive thresholds. The soft 2-gram classifier adds each observed adjacent neuron pair's normalized class-frequency vector to the vote, counting repeated occurrences. It falls back to normalized individual-neuron votes if no pair is recognized. The runner also records balanced accuracy, macro-F1 and test activity.

## Wear, failures, and routing

A significant update is an effective soft-bounded absolute weight change of at least 0.005 in one simulation step. A physical synapse becomes permanently stuck at its 500th significant update. SSALRS (`lrs`) pins the conductance to 1. SSAHRS (`hrs`) pins it to 0.01. SSAMRS (`mrs`) pins it to 0.505, the conductance midpoint. Physical counters and faults persist between cycles, while healthy conductances, adaptive thresholds, transient state and readout are rebuilt. Reset programming and the forced conductance jump are excluded from wear. These thresholds describe the simulated stress model.

Every strategy uses identity routing in cycle 1. Continuous redistribution (`spread_stress`) uses the full next-cycle training subset's mean pixel intensities to estimate the activity distribution, then maps more active inputs to less-worn physical devices. Local routing assigns complete source fields to physical groups before permuting slots within each field. Fully connected routing sorts slots independently for each hidden excitatory neuron. The strategy `spread_until_failure` applies redistribution while the network starts the cycle fault-free and returns to identity routing from the cycle after the first observed failure. `no_remap` uses identity throughout.

## Preset provenance

- The local SSALRS preset matches the saved campaign configurations for all three redistribution strategies. For saved runs extended to 60 cycles, the paper analysis uses the first 30 cycles.
- Local SSAMRS matches the archived 30-cycle launcher. Local SSAHRS uses the same local hyperparameters with the HRS fault mode. The original SSAHRS campaign configuration was unavailable for comparison.
- Fully connected 900-neuron SSALRS matches the saved campaign configuration, limited to 30 cycles.
- Fully connected 324-neuron SSALRS uses the documented 324-neuron launcher settings with SSALRS selected. The documented launcher used SSAHRS. The original 324-neuron SSALRS campaign configuration was unavailable for comparison.
- The seed study repeats the confirmed local SSALRS configurations. Seeds default to 0 through 4 and can be selected explicitly.

Each new campaign writes the resolved parameters to `config.json`. Use existing campaign results with the figure commands when reproducing figures from historical data. Scientific setting mismatches and different saved sample selections within paired runs raise errors. For legacy data with missing metadata, the paper command reports which checks could be performed. The seed report requires complete pairing evidence.

## Outputs and resume

Each campaign writes `summary.json` and `summary.csv` with one record per completed cycle. The `epoch` column is the one-based training cycle. Accuracy and failed fraction are stored as fractions. Paper tables explicitly label percentage and percentage-point columns. Failed fractions and average wear use the physical plastic synapse count.

Each cycle folder holds the class IDs and sample indices, routing state, physical connection and wear arrays, metrics, model checkpoint, and diagnostic PNGs. The cycle folders are required for exact sampling checks, pixel analysis, branching, and resume. Preserve the campaign root and cycle folders together. The original filenames and checkpoint layout are retained for existing tooling.

Resume inherits the saved experiment settings. An interrupted cycle is retrained from the preceding cycle's saved physical state, or from the original initialization for cycle 1. Partial output is archived under `interrupted_cycles/`. The `--epochs` option for the lower-level runner is the total target cycle count.
