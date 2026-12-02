#!/usr/bin/env python
"""Train a classifier with the Gaussian-coupled softmax layer (or a plain softmax).

Examples
--------
Semi-supervised BloodMNIST with 10 labels per class::

    python train.py --config configs/medmnist/bloodmnist.yaml --labels_per_class 10 --seed 1

Discriminative baseline (same backbone, softmax output)::

    python train.py --config configs/medmnist/bloodmnist.yaml --labels_per_class 10 --seed 1 --method softmax

All options can be given on the command line; ``--config`` only changes the
defaults.  Run ``python train.py --help`` for the full list.
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torchvision as tv

from gcsoftmax import METHODS, Classifier, SGLDSampler, build_backbone, list_backbones
from gcsoftmax.data import dataset_names, get_dataloaders, get_info
from gcsoftmax.metrics import evaluate_classifier
from gcsoftmax.utils import Tee, get_device, makedirs, parse_args_with_config, save_json, set_seed

ROOT = os.path.dirname(os.path.abspath(__file__))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--dataset", type=str, default="bloodmnist", choices=dataset_names())
    g.add_argument("--data_root", type=str, default="./data")
    g.add_argument("--labels_per_class", type=int, default=10,
                   help="number of labeled samples per class (<= 0: fully supervised)")
    g.add_argument("--n_valid", type=int, default=1000,
                   help="number of training samples held out for validation")
    g.add_argument("--split_seed", type=int, default=None,
                   help="seed of the train/valid/labeled split (default: --seed)")
    g.add_argument("--sigma", type=float, default=0.03, help="std of Gaussian noise added to inputs")
    g.add_argument("--num_workers", type=int, default=4)

    g = p.add_argument_group("model")
    g.add_argument("--method", type=str, default="gc_softmax", choices=METHODS,
                   help="gc_softmax: proposed hybrid model, softmax: discriminative baseline")
    g.add_argument("--backbone", type=str, default="wideresnet", choices=list_backbones())
    g.add_argument("--backbone_args", type=json.loads, default={}, metavar="JSON",
                   help='keyword arguments of the backbone, e.g. \'{"depth": 16, "widen_factor": 4}\'')
    g.add_argument("--var_mode", type=str, default="trainable", choices=("trainable", "shared"),
                   help="covariance parameterization of the Gaussians")

    g = p.add_argument_group("optimization")
    g.add_argument("--optimizer", type=str, default="adam", choices=("adam", "sgd"))
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--batch_size", type=int, default=128)
    g.add_argument("--n_epochs", type=int, default=100)
    g.add_argument("--warmup_iters", type=int, default=1000,
                   help="iterations of linear learning-rate warm-up (<= 0: none)")
    g.add_argument("--decay_epochs", type=int, nargs="*", default=[],
                   help="epochs at which the learning rate is multiplied by --decay_rate")
    g.add_argument("--decay_rate", type=float, default=0.3)

    g = p.add_argument_group("loss weights (gc_softmax)")
    g.add_argument("--p_y_given_x_weight", type=float, default=1.0, help="cross-entropy on labeled data")
    g.add_argument("--p_x_weight", type=float, default=1.0, help="log p(x) on all training data (needs SGLD)")
    g.add_argument("--hybrid_weight", type=float, default=0.1,
                   help="precision lambda of the joint prior coupling both models (Eq. 12)")

    g = p.add_argument_group("SGLD (gc_softmax)")
    g.add_argument("--n_steps", type=int, default=20, help="Langevin steps per iteration")
    g.add_argument("--sgld_lr", type=float, default=0.1, help="step size of the gradient term")
    g.add_argument("--sgld_std", type=float, default=0.01, help="std of the Langevin noise")
    g.add_argument("--buffer_size", type=int, default=10000, help="replay buffer size")
    g.add_argument("--reinit_freq", type=float, default=0.05)
    g.add_argument("--class_cond_p_x_sample", action="store_true",
                   help="sample from p(x|y)p(y) instead of p(x)")

    g = p.add_argument_group("logging")
    g.add_argument("--results_root", type=str, default="./results")
    g.add_argument("--exp_name", type=str, default=None,
                   help="experiment name (default: <dataset>_l<labels>_<method>)")
    g.add_argument("--save_dir", type=str, default=None,
                   help="output directory (default: <results_root>/<exp_name>/seed<seed>)")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--device", type=str, default="auto")
    g.add_argument("--eval_every", type=int, default=1, help="epochs between validation")
    g.add_argument("--print_every", type=int, default=100, help="iterations between log lines")
    g.add_argument("--plot_every", type=int, default=0,
                   help="iterations between saving SGLD samples (0: never)")
    g.add_argument("--ckpt_every", type=int, default=0, help="epochs between extra checkpoints (0: never)")
    g.add_argument("--no_test", action="store_true", help="skip the test-set evaluation after training")
    return p


def resolve_paths(args):
    if args.split_seed is None:
        args.split_seed = args.seed
    if args.exp_name is None:
        args.exp_name = f"{args.dataset}_l{args.labels_per_class}_{args.method}"
    if args.save_dir is None:
        args.save_dir = os.path.join(args.results_root, args.exp_name, f"seed{args.seed}")
    makedirs(args.save_dir)
    return args


def build_model(args, info):
    backbone = build_backbone(args.backbone, in_channels=info["n_ch"], **(args.backbone_args or {}))
    return Classifier(backbone, info["n_classes"], method=args.method, var_mode=args.var_mode)


def build_optimizer(args, model):
    if args.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                weight_decay=args.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)


def save_checkpoint(path, model, sampler, args, epoch, best_valid_acc):
    torch.save({
        "model_state_dict": model.state_dict(),
        "sampler_state_dict": sampler.state_dict() if sampler is not None else None,
        "args": vars(args),
        "epoch": epoch,
        "best_valid_acc": best_valid_acc,
    }, path)


def save_image_grid(x, path, nrow):
    tv.utils.save_image(torch.clamp(x, -1, 1), path, normalize=True, nrow=nrow)


class DivergenceError(RuntimeError):
    pass


def train(args):
    device = get_device(args.device)
    set_seed(args.seed)
    print(f"[setup] device={device}")
    print("[args] " + " ".join(f"{k}={v}" for k, v in sorted(vars(args).items())))

    loaders = get_dataloaders(args)
    info = loaders["info"]
    model = build_model(args, info).to(device)
    print(f"[model] {args.method} / {args.backbone} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    optim = build_optimizer(args, model)

    use_sgld = model.is_generative and args.p_x_weight > 0
    sampler = None
    if model.is_generative:
        sampler = SGLDSampler((info["n_ch"], info["im_sz"], info["im_sz"]), info["n_classes"],
                              buffer_size=args.buffer_size, n_steps=args.n_steps,
                              step_size=args.sgld_lr, noise_std=args.sgld_std,
                              reinit_freq=args.reinit_freq, device=device)

    best_path = os.path.join(args.save_dir, "best_valid_ckpt.pt")
    last_path = os.path.join(args.save_dir, "last_ckpt.pt")
    best_valid_acc = -1.0
    cur_iter = 0
    reset_decay = 1.0       # learning-rate multiplier after a divergence
    additional_steps = 0    # extra SGLD steps after a divergence
    t0 = time.time()

    for epoch in range(args.n_epochs):
        if epoch in args.decay_epochs:
            for group in optim.param_groups:
                group["lr"] *= args.decay_rate
            print(f"[lr] decayed to {optim.param_groups[0]['lr']:.2e}")
        try:
            model.train()
            for x_unlab, _ in loaders["train"]:
                if args.warmup_iters > 0 and cur_iter <= args.warmup_iters:
                    lr = args.lr * reset_decay * cur_iter / float(args.warmup_iters)
                    for group in optim.param_groups:
                        group["lr"] = lr

                x_unlab = x_unlab.to(device)
                x_lab, y_lab = next(loaders["labeled"])
                x_lab, y_lab = x_lab.to(device), y_lab.to(device).view(-1).long()

                loss = torch.zeros((), device=device)
                log = {}

                # --- generative term: maximize log p(x) by contrastive divergence
                if use_sgld:
                    y_q = None
                    if args.class_cond_p_x_sample:
                        y_q = torch.randint(0, info["n_classes"], (args.batch_size,), device=device)
                    x_q = sampler.sample(model, batch_size=args.batch_size, y=y_q,
                                         n_steps=args.n_steps + additional_steps)
                    fp = model.log_px(x_unlab).mean()
                    fq = model.log_px(x_q).mean()
                    loss = loss + args.p_x_weight * (fq - fp)
                    log.update(fp=fp.item(), fq=fq.item())

                # --- discriminative term: cross-entropy on labeled data
                if args.p_y_given_x_weight > 0:
                    logits = model(x_lab)
                    ce = nn.functional.cross_entropy(logits, y_lab)
                    loss = loss + args.p_y_given_x_weight * ce
                    log.update(ce=ce.item(), acc=(logits.argmax(1) == y_lab).float().mean().item())

                # --- joint prior coupling the two models (Eq. 12)
                if model.is_generative and args.hybrid_weight > 0:
                    coupling = model.coupling_loss()
                    loss = loss + args.hybrid_weight * coupling
                    log.update(coupling=coupling.item())

                if not torch.isfinite(loss) or loss.abs().item() > 1e8:
                    raise DivergenceError(f"loss diverged ({loss.item()})")

                optim.zero_grad()
                loss.backward()
                optim.step()
                cur_iter += 1

                if cur_iter % args.print_every == 0:
                    msg = " ".join(f"{k}={v:.4f}" for k, v in log.items())
                    print(f"[train] epoch {epoch} iter {cur_iter} loss={loss.item():.4f} {msg} "
                          f"({(time.time() - t0) / 60:.1f} min)")
                if use_sgld and args.plot_every > 0 and cur_iter % args.plot_every == 0:
                    save_image_grid(x_q, os.path.join(args.save_dir, f"samples_{cur_iter:07d}.png"),
                                    nrow=int(args.batch_size ** 0.5))

            # --- validation
            if epoch % args.eval_every == 0 or epoch == args.n_epochs - 1:
                res = evaluate_classifier(model, loaders["valid"], device)
                print(f"[valid] epoch {epoch} acc={100 * res['accuracy']:.2f}% ece={100 * res['ece']:.2f}% "
                      f"nll={res['nll']:.4f}")
                if res["accuracy"] > best_valid_acc:
                    best_valid_acc = res["accuracy"]
                    save_checkpoint(best_path, model, sampler, args, epoch, best_valid_acc)
                    print(f"[valid] new best ({100 * best_valid_acc:.2f}%) saved to {best_path}")
            save_checkpoint(last_path, model, sampler, args, epoch, best_valid_acc)
            if args.ckpt_every > 0 and epoch % args.ckpt_every == 0:
                save_checkpoint(os.path.join(args.save_dir, f"ckpt_{epoch:04d}.pt"),
                                model, sampler, args, epoch, best_valid_acc)

        except DivergenceError as e:
            # Recover from the best checkpoint with a smaller learning rate and
            # longer SGLD chains (same strategy as the original code).
            restore = best_path if os.path.exists(best_path) else last_path
            if not os.path.exists(restore):
                raise
            print(f"[warn] {e}; restoring {restore}")
            ckpt = torch.load(restore, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            if sampler is not None and ckpt["sampler_state_dict"] is not None:
                sampler.load_state_dict(ckpt["sampler_state_dict"])
            reset_decay *= 0.5
            for group in optim.param_groups:
                group["lr"] *= reset_decay
            additional_steps += 10
            print(f"[warn] lr multiplier={reset_decay}, SGLD steps={args.n_steps + additional_steps}")

    print(f"[done] best validation accuracy {100 * best_valid_acc:.2f}% ({(time.time() - t0) / 60:.1f} min)")
    return best_path


def main(argv=None):
    args = resolve_paths(parse_args_with_config(build_parser(), argv))
    with Tee(os.path.join(args.save_dir, "log.txt")):
        save_json(vars(args), os.path.join(args.save_dir, "params.json"))
        best_path = train(args)
        if not args.no_test:
            from evaluate import evaluate_checkpoint
            evaluate_checkpoint(best_path, args.save_dir, data_root=args.data_root,
                                batch_size=args.batch_size, num_workers=args.num_workers, device=args.device)


if __name__ == "__main__":
    main()
