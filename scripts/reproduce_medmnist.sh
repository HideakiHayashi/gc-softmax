#!/usr/bin/env bash
# Reproduce one cell of Table I.
# Usage: bash scripts/reproduce_medmnist.sh <dataset> <labels_per_class> <method> [n_seeds] [extra args]
#   dataset : bloodmnist dermamnist organamnist organcmnist organsmnist pneumoniamnist
#   method  : gc_softmax (proposed) | softmax (baseline)
# Example: bash scripts/reproduce_medmnist.sh bloodmnist 10 gc_softmax 5
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET=${1:?dataset}; LABELS=${2:?labels_per_class}; METHOD=${3:?method}; N_SEEDS=${4:-5}
shift $(( $# < 4 ? $# : 4 ))
# lambda (precision of the joint prior) selected on the validation set in the paper
LAMBDA=0.1
if [ "$LABELS" -ge 10 ] && [ "$DATASET" != "organamnist" ]; then LAMBDA=0.01; fi
for SEED in $(seq 1 "$N_SEEDS"); do
  python train.py --config configs/medmnist/$DATASET.yaml \
    --method "$METHOD" --labels_per_class "$LABELS" --hybrid_weight $LAMBDA --seed "$SEED" "$@"
done
python scripts/aggregate_results.py results
