#!/usr/bin/env bash
# Reproduce the synthetic-data experiment (Sec. IV-A, Fig. 4).
# Usage: bash scripts/reproduce_synthetic.sh [extra args passed to train_synthetic.py]
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/synthetic.yaml
python train_synthetic.py --config $CFG --method softmax "$@"                      # discriminative model only
python train_synthetic.py --config $CFG --method gc_softmax "$@"                   # proposed hybrid model
python train_synthetic.py --config $CFG --method softmax --fully_supervised "$@"   # fully supervised reference
echo "=== summary ==="
for f in results/synthetic/*/summary.json; do
  python -c "import json,sys; s=json.load(open('$f')); print(f\"{s['exp_name']:<32} acc {s['accuracy_mean']:.2f} ({s['accuracy_std']:.4f}) %  ECE {s['ece_mean']:.2f} ({s['ece_std']:.4f}) %\")"
done
