"""Classification accuracy, expected calibration error, reliability diagrams."""

import numpy as np
import torch
import torch.nn.functional as F


def expected_calibration_error(probs, labels, n_bins=10):
    """Expected calibration error (ECE) of a multi-class classifier.

    The confidence of a prediction is the maximum class probability.  The
    confidence range (0, 1] is divided into ``n_bins`` equal-width bins and

        ECE = sum_m |B_m| / n * |acc(B_m) - conf(B_m)|

    is computed (Guo et al., ICML 2017).

    Args:
        probs: ``(N, C)`` array of class probabilities.
        labels: ``(N,)`` array of true labels.
        n_bins: Number of bins.
    Returns:
        ``(ece, bin_stats)`` where ``bin_stats`` is a dict with per-bin
        ``count``, ``accuracy`` and ``confidence`` arrays.
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index m such that conf in ((m-1)/M, m/M]
    bin_ids = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)

    count = np.zeros(n_bins)
    acc = np.zeros(n_bins)
    avg_conf = np.zeros(n_bins)
    for m in range(n_bins):
        mask = bin_ids == m
        count[m] = mask.sum()
        if count[m] > 0:
            acc[m] = correct[mask].mean()
            avg_conf[m] = conf[mask].mean()
    n = len(conf)
    ece = float(np.sum(count / n * np.abs(acc - avg_conf)))
    return ece, {"edges": edges, "count": count, "accuracy": acc, "confidence": avg_conf}


def reliability_diagram(probs, labels, path, n_bins=10, title=None):
    """Save a confidence histogram and a reliability diagram (cf. Fig. 7)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probs = np.asarray(probs)
    labels = np.asarray(labels)
    ece, stats = expected_calibration_error(probs, labels, n_bins)
    edges = stats["edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = 1.0 / n_bins
    freq = stats["count"] / max(len(labels), 1)
    conf = probs.max(1)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(4, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2]})
    ax0.bar(centers, freq, width=width, color="tab:blue", edgecolor="k")
    ax0.axvline(conf.mean(), color="k", linestyle="--", label="avg. confidence")
    ax0.set_ylabel("Frequency")
    ax0.set_title("Confidence histogram" if title is None else title)
    ax0.legend(loc="upper left", fontsize=8)

    acc = stats["accuracy"]
    gap_bottom = np.minimum(acc, centers)
    gap_height = np.abs(acc - centers)
    ax1.bar(centers, acc, width=width, color="tab:blue", edgecolor="k", label="accuracy")
    ax1.bar(centers, gap_height, bottom=gap_bottom, width=width, color="tab:red",
            alpha=0.5, edgecolor="r", label="gap")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"Reliability diagram (ECE = {100 * ece:.2f}%)")
    ax1.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ece


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    """Compute accuracy, ECE and NLL of ``model`` on ``loader``.

    Returns:
        dict with ``accuracy``, ``ece``, ``nll`` (floats), ``probs`` and
        ``labels`` (numpy arrays).
    """
    was_training = model.training
    model.eval()
    probs, labels, nlls = [], [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device).view(-1).long()
        logits = model(x)
        nlls.append(F.cross_entropy(logits, y, reduction="none").cpu())
        probs.append(F.softmax(logits, dim=1).cpu())
        labels.append(y.cpu())
    model.train(was_training)
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    nll = float(torch.cat(nlls).mean())
    accuracy = float((probs.argmax(1) == labels).mean())
    ece, _ = expected_calibration_error(probs, labels)
    return {"accuracy": accuracy, "ece": ece, "nll": nll, "probs": probs, "labels": labels}
