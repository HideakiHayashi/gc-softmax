"""Gaussian-coupled softmax: a hybrid of generative and discriminative models."""

from .classifier import METHODS, Classifier
from .layers import GaussianCoupledSoftmax
from .models import build_backbone, list_backbones, register_backbone
from .sgld import SGLDSampler

__version__ = "1.0.0"

__all__ = [
    "Classifier",
    "GaussianCoupledSoftmax",
    "METHODS",
    "SGLDSampler",
    "build_backbone",
    "list_backbones",
    "register_backbone",
]
