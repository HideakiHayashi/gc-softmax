#!/usr/bin/env bash
# Reproduce one row of Table II (generic image datasets, 10 labels per class).
# Usage: bash scripts/reproduce_generic.sh <dataset> <method> [n_seeds] [extra args]
#   dataset : cifar10 svhn mnist fashion
#   method  : gc_softmax (proposed) | softmax (baseline)
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET=${1:?dataset}; METHOD=${2:?method}; N_SEEDS=${3:-5}
shift $(( $# < 3 ? $# : 3 ))
for SEED in $(seq 1 "$N_SEEDS"); do
  python train.py --config configs/generic/$DATASET.yaml --method "$METHOD" --seed "$SEED" "$@"
done
python scripts/aggregate_results.py results
