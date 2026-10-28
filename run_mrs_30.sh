#!/usr/bin/env bash
# Run from the repository root with the Python environment activated.
set -euo pipefail
method="${1:-}"
case "$method" in
  no_remap|spread_stress) ;;
  *) echo 'Usage: bash run_mrs_30.sh {no_remap|spread_stress}' >&2; exit 2 ;;
esac
python -m synaptic_stress run \
  --dataset mnist --data-dir datasets \
  --classes-per-cycle 5 --class-policy per-cycle \
  --epochs 30 --train-limit 10000 --assign-limit 5000 --test-limit 4000 \
  --crop-size 20 --kernel-size 12 --stride 4 --n-filters 100 \
  --time-steps 250 --max-rate-hz 60 --w-min 0.01 \
  --nu-pre 0.012 --nu-post 0.003 --theta-scale 0.5 \
  --significant-update-threshold 0.005 --failure-after-updates 500 \
  --failure-mode mrs --remap-method "$method" --no-stop-on-failure \
  --seed 0 --threads 2 --device cpu \
  --output-dir "stress_5class/mrs/mnist_5class_mrs500_${method}_30cycles"
