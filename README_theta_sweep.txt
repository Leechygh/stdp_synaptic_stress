Theta-scale sweep patch for the November 7 2026 stdp_synaptic_stress_diehl_cook.zip repository.

Copy this overlay into your existing repository, preserving relative paths:
  synaptic_stress/evaluate_readouts.py  (replace existing file)
  scripts/run_theta_sweep.ps1         (new file)

Run from repo root with PowerShell:
  python -m synaptic_stress evaluate-readouts --help
  .\scripts\run_theta_sweep.ps1 -Checkpoint "results\diehl_cook_10k_theta_plus_010\01_mnist" -DataDir "datasets"

Replace the checkpoint path with your actual completed saved-cycle folder.
You may instead pass -Checkpoint path\to\local_diehl_cook_conductance.pth.

The sweep performs 4 inference-only evaluations at theta scale 0.5, 0.25, 0.1, 0.0.
For all scales, --rebuild-assignment rebuilds neuron and spike-pair statistics using
saved assign_indices.npy; testing uses the saved test_indices.npy.
Does NOT retrain, update saved weights, or overwrite the checkpoint.

Outputs (default):
  CYCLE/theta_sweep/theta_0p5/
  CYCLE/theta_sweep/theta_0p25/
  CYCLE/theta_sweep/theta_0p1/
  CYCLE/theta_sweep/theta_0p0/
  CYCLE/theta_sweep/summary.csv

Each subfolder contains metrics.json, predictions.csv and confusion matrices.
For a different output folder specify -OutputRoot "path\to\folder".
Existing non-empty output folders are intentionally not overwritten.

If script execution policy blocks the .ps1 file, use in PowerShell:
  powershell -ExecutionPolicy Bypass -File .\scripts\run_theta_sweep.ps1 -Checkpoint "..." -DataDir "datasets"

Reminder: stochastic Poisson resampling and silence retries can change the input
realizations across theta settings. The saved index sets and per-stage seeds are
consistent, but precisely matching input spike trains requires caching encoded inputs.
