#!/usr/bin/env python
"""Semi-supervised classification of synthetic 2-D Gaussian data (Sec. IV-A).

The Gaussian-coupled softmax layer is used stand-alone (no feature-extraction
network).  For every seed a dataset is generated (or loaded from
``--data_root``), the model is trained and evaluated, and a figure of the
posterior probabilities over the test data is saved.

Examples::

    python train_synthetic.py                                   # proposed, lambda=10, seeds 0-9
    python train_synthetic.py --method softmax                  # labeled data only
    python train_synthetic.py --method softmax --fully_supervised
    python train_synthetic.py --hybrid_weight 1 --seeds 0 1 2
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gcsoftmax.data import synthetic
from gcsoftmax.layers import GaussianCoupledSoftmax, labeled_generative_loss, unlabeled_generative_loss
from gcsoftmax.metrics import expected_calibration_error, reliability_diagram
from gcsoftmax.utils import Tee, makedirs, parse_args_with_config, save_json, set_seed


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", type=str, default="gc_softmax", choices=("gc_softmax", "softmax"))
    p.add_argument("--fully_supervised", action="store_true",
                   help="use the labels of all training samples (reference upper bound)")
    p.add_argument("--hybrid_weight", type=float, default=10.0, help="precision lambda of the joint prior")
    p.add_argument("--var_mode", type=str, default="trainable", choices=("trainable", "shared"))
    p.add_argument("--n_epochs", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--labeled_batch_size", type=int, default=2)
    p.add_argument("--unlabeled_batch_size", type=int, default=16)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)),
                   help="one dataset is generated and one model trained per seed")
    g = p.add_argument_group("data generation")
    g.add_argument("--data_root", type=str, default="./data/synthetic")
    g.add_argument("--n_labeled", type=int, default=5, help="labeled samples per class")
    g.add_argument("--n_unlabeled", type=int, default=95, help="unlabeled samples per class")
    g.add_argument("--n_test", type=int, default=1000, help="test samples per class")
    g.add_argument("--data_sigma", type=float, default=0.5, help="std of each class")
    p.add_argument("--results_root", type=str, default="./results/synthetic")
    p.add_argument("--exp_name", type=str, default=None)
    return p


def make_loaders(data, args):
    def loader(x, y, bs):
        ds = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True)

    if args.fully_supervised:  # every training sample is labeled
        x = np.concatenate([data["labeled_x"], data["unlabeled_x"]])
        y = np.concatenate([data["labeled_y"], data["unlabeled_y"]])
    else:
        x, y = data["labeled_x"], data["labeled_y"]
    return (loader(x, y, args.labeled_batch_size),
            loader(data["unlabeled_x"], data["unlabeled_y"], args.unlabeled_batch_size))


def run_seed(seed, args):
    set_seed(seed)
    data = synthetic.load_or_make(os.path.join(args.data_root, str(seed)), seed, n_labeled=args.n_labeled,
                                  n_unlabeled=args.n_unlabeled, n_test=args.n_test, sigma=args.data_sigma)
    out_dir = makedirs(os.path.join(args.results_root, args.exp_name, f"seed{seed}"))
    synthetic.plot(data, os.path.join(out_dir, "train_data.png"))
    labeled_loader, unlabeled_loader = make_loaders(data, args)

    n_dim = data["labeled_x"].shape[1]
    if args.method == "gc_softmax":
        model = GaussianCoupledSoftmax(n_dim, 2, var_mode=args.var_mode)
    else:
        model = nn.Linear(n_dim, 2)
    optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)

    # --- training
    model.train()
    for epoch in range(args.n_epochs):
        running = 0.0
        if args.method == "gc_softmax":
            batches = zip(labeled_loader, unlabeled_loader)
        else:  # the softmax model only sees labeled data
            batches = ((b, None) for b in labeled_loader)
        for (x_l, y_l), unlabeled in batches:
            loss = F.cross_entropy(model(x_l), y_l)
            if args.method == "gc_softmax":
                x_u = unlabeled[0]
                loss = loss + labeled_generative_loss(model.log_likelihood(x_l), y_l)
                loss = loss + unlabeled_generative_loss(model.log_likelihood(x_u))
                loss = loss + args.hybrid_weight * model.coupling_loss()
            optim.zero_grad()
            loss.backward()
            optim.step()
            running += loss.item()
        if (epoch + 1) % 100 == 0:
            print(f"[seed {seed}] epoch {epoch + 1} loss={running:.4f}")

    # --- test
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(data["test_x"])
        probs = F.softmax(model(x_t), dim=1).numpy()
    labels = data["test_y"]
    acc = float((probs.argmax(1) == labels).mean())
    ece = reliability_diagram(probs, labels, os.path.join(out_dir, "reliability.png"))
    plot_posterior(data["test_x"], probs[:, 0], os.path.join(out_dir, "posterior.png"), acc)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    metrics = {"seed": seed, "method": args.method, "fully_supervised": args.fully_supervised,
               "hybrid_weight": args.hybrid_weight, "accuracy": acc, "ece": ece}
    save_json(metrics, os.path.join(out_dir, "metrics.json"))
    print(f"[seed {seed}] test accuracy={100 * acc:.2f}% ece={100 * ece:.2f}%")
    return metrics


def plot_posterior(x, p_class0, path, acc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.4, 4))
    sc = ax.scatter(x[:, 0], x[:, 1], c=p_class0, cmap="seismic_r", vmin=0, vmax=1, s=8)
    fig.colorbar(sc, ax=ax, label="P(class 0 | x)")
    ax.set_aspect("equal")
    ax.set_title(f"Posterior on test data (acc = {100 * acc:.1f}%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    args = parse_args_with_config(build_parser(), argv)
    if args.exp_name is None:
        tag = "full" if args.fully_supervised else "semi"
        args.exp_name = f"{args.method}_{tag}" + (f"_lambda{args.hybrid_weight:g}" if args.method == "gc_softmax" else "")
    out_root = makedirs(os.path.join(args.results_root, args.exp_name))
    with Tee(os.path.join(out_root, "log.txt")):
        save_json(vars(args), os.path.join(out_root, "params.json"))
        results = [run_seed(s, args) for s in args.seeds]
        acc = np.array([r["accuracy"] for r in results]) * 100
        ece = np.array([r["ece"] for r in results]) * 100
        summary = {"exp_name": args.exp_name, "n_seeds": len(results),
                   "accuracy_mean": acc.mean(), "accuracy_std": acc.std(ddof=1) if len(acc) > 1 else 0.0,
                   "ece_mean": ece.mean(), "ece_std": ece.std(ddof=1) if len(ece) > 1 else 0.0,
                   "per_seed": results}
        save_json(summary, os.path.join(out_root, "summary.json"))
        print(f"[summary] {args.exp_name}: accuracy {acc.mean():.2f} ({summary['accuracy_std']:.4f}) %, "
              f"ECE {ece.mean():.2f} ({summary['ece_std']:.4f}) % over {len(results)} seeds")


if __name__ == "__main__":
    main()
