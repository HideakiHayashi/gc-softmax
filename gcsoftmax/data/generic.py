"""Generic image datasets provided by torchvision."""

import torchvision as tv


def build(name, root, split, transform):
    train = split == "train"
    if name == "cifar10":
        return tv.datasets.CIFAR10(root=root, train=train, transform=transform, download=True)
    if name == "svhn":
        return tv.datasets.SVHN(root=root, split=split, transform=transform, download=True)
    if name == "mnist":
        return tv.datasets.MNIST(root=root, train=train, transform=transform, download=True)
    if name == "fashion":
        return tv.datasets.FashionMNIST(root=root, train=train, transform=transform, download=True)
    raise KeyError(f"unknown torchvision dataset {name!r}")
