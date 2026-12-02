#!/usr/bin/env python
"""Generate images from the generative part of a trained model with SGLD.

Two modes are available:

* ``buffer`` (default, used for the figures in the paper's appendix): the
  samples stored in the replay buffer at the end of training are classified
  by the discriminative part, and ``n_per_class`` samples are shown per
  predicted class.
* ``conditional``: fresh class-conditional chains are run from noise by
  sampling ``p(x | y)`` for every class.

Example::

    python generate.py results/cifar10_l10_gc_softmax/seed1/best_valid_ckpt.pt --mode buffer
"""

import argparse
import os

import torch
import torchvision as tv

from evaluate import load_model
from gcsoftmax import SGLDSampler
from gcsoftmax.data import get_info
from gcsoftmax.utils import get_device, makedirs, set_seed


def save_grid(rows, path, n_per_class):
    """``rows`` is a list (one per class) of tensors ``(n, C, H, W)``."""
    grid = torch.cat(rows, 0)
    tv.utils.save_image(torch.clamp(grid, -1, 1), path, normalize=True, nrow=n_per_class, padding=1)


@torch.no_grad()
def classify_buffer(model, buffer, device, batch_size=256):
    preds = []
    for i in range(0, buffer.size(0), batch_size):
        preds.append(model(buffer[i:i + batch_size].to(device)).argmax(1).cpu())
    return torch.cat(preds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=str)
    p.add_argument("--mode", type=str, default="buffer", choices=("buffer", "conditional"))
    p.add_argument("--n_per_class", type=int, default=10)
    p.add_argument("--n_steps", type=int, default=100, help="SGLD steps (conditional mode)")
    p.add_argument("--sgld_lr", type=float, default=None, help="default: training value")
    p.add_argument("--sgld_std", type=float, default=None, help="default: training value")
    p.add_argument("--save_dir", type=str, default=None, help="default: directory of the checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)
    model, targs, ckpt = load_model(args.checkpoint, device)
    if not model.is_generative:
        raise SystemExit("the checkpoint was trained with method='softmax', which has no generative model")
    info = get_info(targs.dataset)
    save_dir = makedirs(args.save_dir or os.path.dirname(args.checkpoint))
    model.eval()

    if args.mode == "buffer":
        buffer = ckpt["sampler_state_dict"]["buffer"]
        preds = classify_buffer(model, buffer, device)
        rows = []
        for c in range(info["n_classes"]):
            x_c = buffer[preds == c][:args.n_per_class]
            if x_c.size(0) < args.n_per_class:
                pad = torch.zeros(args.n_per_class - x_c.size(0), *buffer.shape[1:])
                x_c = torch.cat([x_c, pad], 0)
            rows.append(x_c)
        counts = [int((preds == c).sum()) for c in range(info["n_classes"])]
        print(f"[generate] buffer samples per predicted class: {counts}")
        path = os.path.join(save_dir, "generated_buffer.png")
    else:
        sampler = SGLDSampler((info["n_ch"], info["im_sz"], info["im_sz"]), info["n_classes"],
                              buffer_size=0, n_steps=args.n_steps,
                              step_size=args.sgld_lr if args.sgld_lr is not None else targs.sgld_lr,
                              noise_std=args.sgld_std if args.sgld_std is not None else targs.sgld_std,
                              device=device)
        rows = []
        for c in range(info["n_classes"]):
            y = torch.full((args.n_per_class,), c, dtype=torch.long, device=device)
            rows.append(sampler.sample(model, y=y, update_buffer=False).cpu())
        path = os.path.join(save_dir, "generated_conditional.png")

    save_grid(rows, path, args.n_per_class)
    print(f"[generate] saved {path} (rows: classes 0..{info['n_classes'] - 1})")


if __name__ == "__main__":
    main()
