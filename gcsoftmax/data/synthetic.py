"""Two-class Gaussian toy data used in Sec. IV-A of the paper.

Each class is an isotropic Gaussian with mean (+1, 0) / (-1, 0).  Only the
``n_labeled`` samples with the largest y-coordinate (class 0) and the smallest
y-coordinate (class 1) are labeled, so that a classifier trained on the
labeled samples alone learns a decision boundary far from the ideal one.
"""

import os

import numpy as np

FILES = ("labeled_x", "labeled_y", "unlabeled_x", "unlabeled_y", "test_x", "test_y")


def make_gaussian_toy(seed, n_labeled=5, n_unlabeled=95, n_test=1000, sigma=0.5, n_dim=2):
    """Generate one dataset.

    Returns:
        dict with ``labeled_x, labeled_y, unlabeled_x, unlabeled_y, test_x, test_y``.
    """
    rng = np.random.RandomState(seed)
    n_train = n_labeled + n_unlabeled
    mean_pos = np.array([1.0, 0.0])
    mean_neg = np.array([-1.0, 0.0])

    pos = sigma * rng.randn(n_train, n_dim) + mean_pos
    order = np.argsort(pos[:, 1])
    pos_labeled, pos_unlabeled = pos[order[:n_labeled]], pos[order[n_labeled:]]

    neg = sigma * rng.randn(n_train, n_dim) + mean_neg
    order = np.argsort(neg[:, 1])
    neg_unlabeled, neg_labeled = neg[order[:n_unlabeled]], neg[order[n_unlabeled:]]

    labeled_x = np.concatenate([pos_labeled, neg_labeled]).astype(np.float32)
    labeled_y = np.concatenate([np.zeros(n_labeled), np.ones(n_labeled)]).astype(np.int64)
    unlabeled_x = np.concatenate([pos_unlabeled, neg_unlabeled]).astype(np.float32)
    unlabeled_y = np.concatenate([np.zeros(n_unlabeled), np.ones(n_unlabeled)]).astype(np.int64)

    test_x = np.concatenate([sigma * rng.randn(n_test, n_dim) + mean_pos,
                             sigma * rng.randn(n_test, n_dim) + mean_neg]).astype(np.float32)
    test_y = np.concatenate([np.zeros(n_test), np.ones(n_test)]).astype(np.int64)
    return dict(labeled_x=labeled_x, labeled_y=labeled_y, unlabeled_x=unlabeled_x,
                unlabeled_y=unlabeled_y, test_x=test_x, test_y=test_y)


def save(data, directory):
    os.makedirs(directory, exist_ok=True)
    for k in FILES:
        np.save(os.path.join(directory, k + ".npy"), data[k])


def load(directory):
    return {k: np.load(os.path.join(directory, k + ".npy")) for k in FILES}


def load_or_make(directory, seed, **kwargs):
    """Load the dataset in ``directory`` or generate and save it."""
    if all(os.path.exists(os.path.join(directory, k + ".npy")) for k in FILES):
        return load(directory)
    data = make_gaussian_toy(seed, **kwargs)
    save(data, directory)
    return data


def plot(data, path):
    """Scatter plot of the training data (labeled: filled, unlabeled: hollow)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {0: "tab:blue", 1: "tab:red"}
    fig, ax = plt.subplots(figsize=(4, 4))
    for c in (0, 1):
        m = data["unlabeled_y"] == c
        ax.scatter(data["unlabeled_x"][m, 0], data["unlabeled_x"][m, 1],
                   facecolors="none", edgecolors=colors[c], s=20)
        m = data["labeled_y"] == c
        ax.scatter(data["labeled_x"][m, 0], data["labeled_x"][m, 1], color=colors[c], s=30)
    ax.set_aspect("equal")
    ax.set_title("Training data (filled: labeled)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
