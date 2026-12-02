"""Datasets, semi-supervised splits and data loaders.

All image datasets are described by :data:`DATASET_INFO`, which maps a dataset
name to its number of classes, channels and image size.  The datasets are
downloaded automatically into ``--data_root``.
"""

import numpy as np
import torch
import torchvision.transforms as tr
from torch.utils.data import DataLoader, Subset

from . import medical as _medical
from . import generic as _generic

DATASET_INFO = {
    # Generic image datasets (torchvision)
    "cifar10": dict(n_classes=10, n_ch=3, im_sz=32, source="torchvision"),
    "svhn": dict(n_classes=10, n_ch=3, im_sz=32, source="torchvision"),
    "mnist": dict(n_classes=10, n_ch=1, im_sz=28, source="torchvision"),
    "fashion": dict(n_classes=10, n_ch=1, im_sz=28, source="torchvision"),
    # MedMNIST v2 (28 x 28)
    "bloodmnist": dict(n_classes=8, n_ch=3, im_sz=28, source="medmnist"),
    "dermamnist": dict(n_classes=7, n_ch=3, im_sz=28, source="medmnist"),
    "organamnist": dict(n_classes=11, n_ch=1, im_sz=28, source="medmnist"),
    "organcmnist": dict(n_classes=11, n_ch=1, im_sz=28, source="medmnist"),
    "organsmnist": dict(n_classes=11, n_ch=1, im_sz=28, source="medmnist"),
    "pneumoniamnist": dict(n_classes=2, n_ch=1, im_sz=28, source="medmnist"),
    "pathmnist": dict(n_classes=9, n_ch=3, im_sz=28, source="medmnist"),
    "octmnist": dict(n_classes=4, n_ch=1, im_sz=28, source="medmnist"),
    "breastmnist": dict(n_classes=2, n_ch=1, im_sz=28, source="medmnist"),
    "tissuemnist": dict(n_classes=8, n_ch=1, im_sz=28, source="medmnist"),
}


def dataset_names():
    return sorted(DATASET_INFO)


def get_info(name):
    if name not in DATASET_INFO:
        raise KeyError(f"unknown dataset {name!r}; available: {dataset_names()}")
    return DATASET_INFO[name]


class AddGaussianNoise:
    """Add ``N(0, sigma^2)`` noise to a tensor image (as in JEM)."""

    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, x):
        if self.sigma <= 0:
            return x
        return x + self.sigma * torch.randn_like(x)


def build_transform(info, sigma, train):
    """Pre-processing used in the paper.

    Training images are padded/cropped/flipped; three-channel images are
    scaled to [-1, 1]; Gaussian noise of std ``sigma`` is added to every image.
    """
    ops = []
    if train:
        ops += [tr.Pad(4, padding_mode="reflect"),
                tr.RandomCrop(info["im_sz"]),
                tr.RandomHorizontalFlip()]
    ops.append(tr.ToTensor())
    if info["n_ch"] == 3:
        ops.append(tr.Normalize((.5, .5, .5), (.5, .5, .5)))
    ops.append(AddGaussianNoise(sigma))
    return tr.Compose(ops)


def build_dataset(name, root, split, transform):
    """Instantiate a dataset. ``split`` is ``"train"`` or ``"test"``."""
    info = get_info(name)
    if info["source"] == "torchvision":
        return _generic.build(name, root, split, transform)
    return _medical.build(name, root, split, transform)


def get_targets(dataset):
    """Return the labels of a dataset as a 1-D integer array."""
    for attr in ("targets", "labels"):
        if hasattr(dataset, attr):
            return np.asarray(getattr(dataset, attr)).reshape(-1).astype(np.int64)
    return np.asarray([int(np.squeeze(dataset[i][1])) for i in range(len(dataset))])


def split_indices(targets, n_classes, n_valid, labels_per_class, seed):
    """Split the training set into validation / training / labeled subsets.

    The training set is shuffled with ``seed``; the first ``n_valid`` samples
    form the validation set and the rest the (unlabeled) training set.  From
    the training set the first ``labels_per_class`` samples of each class are
    taken as the labeled set (all samples if ``labels_per_class <= 0``).

    Returns:
        ``(train_inds, labeled_inds, valid_inds)`` as integer arrays.
    """
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(targets))
    valid_inds, train_inds = perm[:n_valid], perm[n_valid:]
    if labels_per_class > 0:
        labeled = []
        for c in range(n_classes):
            inds_c = train_inds[targets[train_inds] == c]
            if len(inds_c) < labels_per_class:
                raise ValueError(f"class {c} has only {len(inds_c)} training samples "
                                 f"(< labels_per_class={labels_per_class})")
            labeled.append(inds_c[:labels_per_class])
        labeled_inds = np.concatenate(labeled)
    else:
        labeled_inds = train_inds.copy()
    return train_inds, labeled_inds, valid_inds


def cycle(loader):
    while True:
        for data in loader:
            yield data


def get_dataloaders(args):
    """Build training loaders from the parsed arguments.

    Uses ``args.dataset, data_root, sigma, n_valid, labels_per_class,
    split_seed, batch_size, num_workers``.

    Returns:
        dict with ``train`` (all training images, labels unused), ``labeled``
        (an infinite iterator over labeled batches), ``valid`` and ``info``.
    """
    info = get_info(args.dataset)
    train_aug = build_dataset(args.dataset, args.data_root, "train", build_transform(info, args.sigma, True))
    train_plain = build_dataset(args.dataset, args.data_root, "train", build_transform(info, args.sigma, False))
    targets = get_targets(train_aug)
    train_inds, labeled_inds, valid_inds = split_indices(
        targets, info["n_classes"], args.n_valid, args.labels_per_class, args.split_seed)

    dset_train = Subset(train_aug, train_inds)
    dset_labeled = Subset(train_aug, labeled_inds)
    dset_valid = Subset(train_plain, valid_inds)

    labeled_bs = min(args.batch_size, len(labeled_inds))
    dload_train = DataLoader(dset_train, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, drop_last=True)
    dload_labeled = DataLoader(dset_labeled, batch_size=labeled_bs, shuffle=True,
                               num_workers=args.num_workers, drop_last=True)
    dload_valid = DataLoader(dset_valid, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, drop_last=False)
    print(f"[data] {args.dataset}: train={len(dset_train)} labeled={len(dset_labeled)} "
          f"valid={len(dset_valid)} (labels_per_class={args.labels_per_class}, split_seed={args.split_seed})")
    return {"train": dload_train, "labeled": cycle(dload_labeled), "valid": dload_valid, "info": info}


def get_test_loader(args):
    info = get_info(args.dataset)
    dset = build_dataset(args.dataset, args.data_root, "test", build_transform(info, args.sigma, False))
    return DataLoader(dset, batch_size=args.batch_size, shuffle=False,
                      num_workers=args.num_workers, drop_last=False)
