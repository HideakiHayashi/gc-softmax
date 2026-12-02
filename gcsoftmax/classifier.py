"""Backbone network + output layer."""

import torch
import torch.nn as nn

from .layers import GaussianCoupledSoftmax

METHODS = ("gc_softmax", "softmax")


class Classifier(nn.Module):
    """A feature-extraction network followed by an output layer.

    Args:
        backbone: Any ``nn.Module`` that maps an image batch to a feature
            matrix of shape ``(B, backbone.last_dim)``.
        n_classes: Number of classes.
        method: ``"gc_softmax"`` uses the Gaussian-coupled softmax layer
            (the proposed hybrid model).  ``"softmax"`` uses a plain fully
            connected layer (the discriminative baseline).
        var_mode: Passed to :class:`GaussianCoupledSoftmax`.
    """

    def __init__(self, backbone, n_classes, method="gc_softmax", var_mode="trainable"):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        self.backbone = backbone
        self.n_classes = n_classes
        self.method = method
        if method == "gc_softmax":
            self.head = GaussianCoupledSoftmax(backbone.last_dim, n_classes, var_mode=var_mode)
        else:
            self.head = nn.Linear(backbone.last_dim, n_classes)

    @property
    def is_generative(self):
        return self.method == "gc_softmax"

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        """Logits of the discriminative model, shape ``(B, C)``."""
        return self.head(self.features(x))

    def log_px(self, x, y=None):
        """Unnormalized log-density of the generative model.

        Args:
            x: Input batch.
            y: Optional ``(B,)`` labels.  If given, ``ln p(x, y)`` is returned
               instead of ``ln p(x)`` (both up to an additive constant).
        Returns:
            Tensor of shape ``(B,)``.
        """
        if not self.is_generative:
            raise RuntimeError("log_px is only available for method='gc_softmax'")
        log_lik = self.head.log_likelihood(self.features(x))
        if y is None:
            return torch.logsumexp(log_lik, dim=1)
        return log_lik.gather(1, y.unsqueeze(1)).squeeze(1)

    def coupling_loss(self):
        if not self.is_generative:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.head.coupling_loss()
