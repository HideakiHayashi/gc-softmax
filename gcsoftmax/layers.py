"""Gaussian-coupled softmax layer.

This module implements the layer proposed in

    H. Hayashi, "A Hybrid of Generative and Discriminative Models Based on the
    Gaussian-coupled Softmax Layer," IEEE TNNLS.

The layer holds two sets of parameters that describe the same linear decision
boundary:

* a discriminative softmax (fully connected) layer with weights ``w_c`` and
  biases ``b_c`` (Eq. 7 in the paper), and
* a generative model made of class-conditional Gaussian distributions with
  per-class means ``mu_c`` and a diagonal covariance ``Sigma`` shared among the
  classes (Eq. 8).

Bayes' theorem associates ``w_c`` with ``Sigma^{-1} mu_c`` and ``b_c`` with
``ln pi_c - 0.5 mu_c^T Sigma^{-1} mu_c`` (Eq. 9).  :meth:`coupling_loss`
penalizes the discrepancy between the associated parameters (Eq. 12), which is
how the discriminative and generative models are blended.
"""

import math

import torch
import torch.nn as nn


class GaussianCoupledSoftmax(nn.Module):
    """Softmax layer coupled with class-conditional Gaussian distributions.

    Args:
        in_features: Dimension of the input feature vector.
        n_classes: Number of classes.
        var_mode: How the diagonal covariance of the Gaussians is parameterized.
            ``"trainable"`` learns one variance per input dimension (shared among
            classes).  ``"shared"`` learns a single scalar variance.
    """

    VAR_MODES = ("trainable", "shared")
    LOG_SIGMA_CLAMP = 7.0

    def __init__(self, in_features, n_classes, var_mode="trainable"):
        super().__init__()
        if var_mode not in self.VAR_MODES:
            raise ValueError(f"var_mode must be one of {self.VAR_MODES}, got {var_mode!r}")
        self.in_features = in_features
        self.n_classes = n_classes
        self.var_mode = var_mode

        # Discriminative model: a plain fully connected layer (logits).
        self.fc = nn.Linear(in_features, n_classes)

        # Generative model: Gaussian mean for each class and a log standard
        # deviation shared among the classes.
        self.mu = nn.Parameter(torch.zeros(n_classes, in_features))
        n_sigma = in_features if var_mode == "trainable" else 1
        self.log_sigma = nn.Parameter(torch.zeros(n_sigma))

        # Uniform class prior ln(pi_c) = -ln(C).
        self.register_buffer("log_prior", torch.full((n_classes,), -math.log(n_classes)))

    # ------------------------------------------------------------------
    # Discriminative model
    # ------------------------------------------------------------------
    def forward(self, z):
        """Return the logits of the discriminative model, shape ``(B, C)``."""
        return self.fc(z)

    # ------------------------------------------------------------------
    # Generative model
    # ------------------------------------------------------------------
    def _clamp_log_sigma(self):
        # Keeps the variance in a numerically safe range.
        self.log_sigma.data.clamp_(-self.LOG_SIGMA_CLAMP, self.LOG_SIGMA_CLAMP)

    def precision(self):
        """Diagonal of ``Sigma^{-1}``; shape ``(D,)`` or ``(1,)``."""
        return torch.exp(-2.0 * self.log_sigma)

    def log_det_sigma_half(self):
        """``0.5 * ln|Sigma|`` as a scalar."""
        if self.var_mode == "trainable":
            return self.log_sigma.sum()
        return self.in_features * self.log_sigma.squeeze()

    def log_likelihood(self, z):
        """Class-conditional log-likelihood ``ln N(z | mu_c, Sigma)``.

        Args:
            z: Feature tensor of shape ``(B, D)``.
        Returns:
            Tensor of shape ``(B, C)``.
        """
        self._clamp_log_sigma()
        diff = z.unsqueeze(1) - self.mu.unsqueeze(0)  # (B, C, D)
        mahalanobis = 0.5 * (diff.pow(2) * self.precision()).sum(-1)  # (B, C)
        const = 0.5 * self.in_features * math.log(2.0 * math.pi)
        return -const - self.log_det_sigma_half() - mahalanobis

    def log_joint(self, z):
        """``ln p(z, c) = ln pi_c + ln N(z | mu_c, Sigma)``; shape ``(B, C)``."""
        return self.log_likelihood(z) + self.log_prior

    def log_marginal(self, z):
        """``ln p(z)`` up to an additive constant; shape ``(B,)``.

        This is the negative energy of the generative part (Eq. 14).
        """
        return torch.logsumexp(self.log_likelihood(z), dim=1)

    # ------------------------------------------------------------------
    # Parameter association (Eq. 9) and coupling prior (Eq. 12)
    # ------------------------------------------------------------------
    def generative_parameters(self):
        """Softmax parameters implied by the generative model.

        Returns:
            ``(weight, bias)`` with shapes ``(C, D)`` and ``(C,)``.
        """
        precision = self.precision()
        weight = self.mu * precision
        bias = self.log_prior - 0.5 * (precision * self.mu.pow(2)).sum(-1)
        return weight, bias

    def coupling_loss(self):
        """Discrepancy between the discriminative and generative parameters.

        Multiplying the returned value by the precision hyper-parameter
        ``lambda`` gives the negative log of the joint prior in Eq. (12).
        """
        gen_weight, gen_bias = self.generative_parameters()
        return torch.norm(self.fc.weight - gen_weight) + torch.norm(self.fc.bias - gen_bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, n_classes={self.n_classes}, var_mode={self.var_mode!r}"


def labeled_generative_loss(log_likelihood, target):
    """Negative log-likelihood of labeled samples under the generative model.

    Args:
        log_likelihood: ``(B, C)`` output of :meth:`GaussianCoupledSoftmax.log_likelihood`.
        target: ``(B,)`` integer class labels.
    """
    return -log_likelihood.gather(1, target.unsqueeze(1)).sum()


def unlabeled_generative_loss(log_likelihood):
    """Negative marginal log-likelihood of unlabeled samples."""
    return -torch.logsumexp(log_likelihood, dim=1).sum()
