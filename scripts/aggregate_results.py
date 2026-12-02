#!/usr/bin/env python
"""Aggregate ``metrics.json`` files written by ``evaluate.py`` into a table.

Every experiment directory ``<results_root>/<exp_name>/seed*/metrics.json`` is
summarized as mean (standard deviation) over seeds.

Examples::

    python scripts/aggregate_results.py results
    python scripts/aggregate_results.py results --csv table.csv
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


def collect(results_root):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(results_root, "*", "seed*", "metrics.json"))):
        exp_name = os.path.basename(os.path.dirname(os.path.dirname(path)))
        with open(path) as f:
            groups[exp_name].append(json.load(f))
    return groups


def summarize(groups):
    rows = []
    for exp_name, metrics in groups.items():
        acc = 100 * np.array([m["accuracy"] for m in metrics])
        ece = 100 * np.array([m["ece"] for m in metrics])
        std = (lambda a: a.std(ddof=1) if len(a) > 1 else 0.0)
        m0 = metrics[0]
        rows.append({
            "experiment": exp_name, "dataset": m0.get("dataset"), "method": m0.get("method"),
            "labels_per_class": m0.get("labels_per_class"), "n_seeds": len(metrics),
            "acc_mean": acc.mean(), "acc_std": std(acc), "ece_mean": ece.mean(), "ece_std": std(ece),
        })
    return rows


def print_markdown(rows):
    print("| Experiment | Dataset | Method | Labels/class | Seeds | ACC (%) | ECE (%) |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['experiment']} | {r['dataset']} | {r['method']} | {r['labels_per_class']} | {r['n_seeds']} "
              f"| {r['acc_mean']:.2f} ({r['acc_std']:.3f}) | {r['ece_mean']:.2f} ({r['ece_std']:.3f}) |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_root", nargs="?", default="results")
    p.add_argument("--csv", type=str, default=None, help="also write the table to this CSV file")
    args = p.parse_args()
    rows = summarize(collect(args.results_root))
    if not rows:
        raise SystemExit(f"no metrics.json found under {args.results_root}")
    print_markdown(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"written {args.csv}")


if __name__ == "__main__":
    main()
