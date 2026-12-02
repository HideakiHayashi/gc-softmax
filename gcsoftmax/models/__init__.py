"""Backbone (feature extraction) networks.

A backbone is any ``nn.Module`` that

* takes an image batch of shape ``(B, in_channels, H, W)``,
* returns a feature matrix of shape ``(B, last_dim)``, and
* exposes the attribute ``last_dim``.

To add a new backbone, implement it in this package and register a builder
function with :func:`register_backbone`::

    @register_backbone("mynet")
    def _build_mynet(in_channels, **kwargs):
        return MyNet(in_channels=in_channels, **kwargs)

It can then be selected with ``--backbone mynet`` and configured through the
``backbone_args`` entry of a YAML config.
"""

from .wideresnet import Wide_ResNet

_BACKBONES = {}


def register_backbone(name):
    def decorator(fn):
        if name in _BACKBONES:
            raise KeyError(f"backbone {name!r} is already registered")
        _BACKBONES[name] = fn
        return fn
    return decorator


def list_backbones():
    return sorted(_BACKBONES)


def build_backbone(name, in_channels, **kwargs):
    """Instantiate a registered backbone."""
    if name not in _BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; available: {list_backbones()}")
    return _BACKBONES[name](in_channels=in_channels, **kwargs)


@register_backbone("wideresnet")
def _build_wideresnet(in_channels, depth=28, widen_factor=10, norm=None, dropout_rate=0.0):
    """Wide-ResNet (default: WRN-28-10 without normalization layers)."""
    return Wide_ResNet(depth=depth, widen_factor=widen_factor, input_channels=in_channels,
                       norm=norm, dropout_rate=dropout_rate)
