#!/usr/bin/env bash
# Reproduce the whole Table I (6 datasets x {1, 10} labels x {softmax, gc_softmax}).
# Usage: bash scripts/reproduce_medmnist_all.sh [n_seeds]
set -euo pipefail
cd "$(dirname "$0")/.."
N_SEEDS=${1:-5}
for DATASET in bloodmnist dermamnist organamnist organcmnist organsmnist pneumoniamnist; do
  for LABELS in 1 10; do
    for METHOD in softmax gc_softmax; do
      bash scripts/reproduce_medmnist.sh $DATASET $LABELS $METHOD "$N_SEEDS"
    done
  done
done
