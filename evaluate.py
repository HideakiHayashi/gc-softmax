#!/usr/bin/env python
"""Evaluate a trained checkpoint on the test set.

Writes ``metrics.json`` (accuracy, ECE, NLL) and ``reliability.png``
(confidence histogram + reliability diagram) next to the checkpoint.

Example::

    python evaluate.py results/bloodmnist_l10_gc_softmax/seed1/best_valid_ckpt.pt
"""

import argparse
import os
from types import SimpleNamespace

import torch

from gcsoftmax import Classifier, build_backbone
from gcsoftmax.data import get_info, get_test_loader
from gcsoftmax.metrics import evaluate_classifier, reliability_diagram
from gcsoftmax.utils import get_device, makedirs, save_json


def load_model(ckpt_path, device):
    """Rebuild the model stored in a checkpoint.

    Returns:
        ``(model, train_args)`` where ``train_args`` is a namespace of the
        arguments used for training.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    targs = SimpleNamespace(**ckpt["args"])
    info = get_info(targs.dataset)
    backbone = build_backbone(targs.backbone, in_channels=info["n_ch"], **(targs.backbone_args or {}))
    model = Classifier(backbone, info["n_classes"], method=targs.method, var_mode=targs.var_mode)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device), targs, ckpt


def evaluate_checkpoint(ckpt_path, save_dir=None, data_root=None, batch_size=None, num_workers=4, device="auto"):
    device = get_device(device)
    model, targs, ckpt = load_model(ckpt_path, device)
    save_dir = makedirs(save_dir or os.path.dirname(ckpt_path))
    loader_args = SimpleNamespace(
        dataset=targs.dataset, data_root=data_root or targs.data_root, sigma=targs.sigma,
        batch_size=batch_size or targs.batch_size, num_workers=num_workers)
    loader = get_test_loader(loader_args)

    res = evaluate_classifier(model, loader, device)
    reliability_diagram(res["probs"], res["labels"], os.path.join(save_dir, "reliability.png"),
                        title=f"{targs.dataset} / {targs.method}")
    metrics = {
        "dataset": targs.dataset, "method": targs.method, "backbone": targs.backbone,
        "labels_per_class": targs.labels_per_class, "seed": targs.seed,
        "hybrid_weight": getattr(targs, "hybrid_weight", None),
        "epoch": ckpt.get("epoch"), "best_valid_acc": ckpt.get("best_valid_acc"),
        "n_test": int(len(res["labels"])),
        "accuracy": res["accuracy"], "ece": res["ece"], "nll": res["nll"],
        "checkpoint": os.path.abspath(ckpt_path),
    }
    save_json(metrics, os.path.join(save_dir, "metrics.json"))
    print(f"[test] {targs.dataset} {targs.method} labels={targs.labels_per_class} seed={targs.seed}: "
          f"acc={100 * res['accuracy']:.2f}% ece={100 * res['ece']:.2f}% nll={res['nll']:.4f}")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=str)
    p.add_argument("--save_dir", type=str, default=None, help="default: directory of the checkpoint")
    p.add_argument("--data_root", type=str, default=None, help="default: value used for training")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    evaluate_checkpoint(args.checkpoint, args.save_dir, args.data_root, args.batch_size,
                        args.num_workers, args.device)


if __name__ == "__main__":
    main()
