#!/usr/bin/env bash
# Reproduce the whole Table II.
# Usage: bash scripts/reproduce_generic_all.sh [n_seeds]
set -euo pipefail
cd "$(dirname "$0")/.."
N_SEEDS=${1:-5}
for DATASET in cifar10 svhn mnist fashion; do
  for METHOD in softmax gc_softmax; do
    bash scripts/reproduce_generic.sh $DATASET $METHOD "$N_SEEDS"
  done
done
