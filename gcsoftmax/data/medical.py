"""MedMNIST v2 datasets (Yang et al., 2021), 28 x 28 resolution."""

import os


def build(name, root, split, transform):
    import medmnist

    info = medmnist.INFO[name]
    cls = getattr(medmnist, info["python_class"])
    os.makedirs(root, exist_ok=True)
    return cls(split=split, transform=transform, download=True, root=root)
