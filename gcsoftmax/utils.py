"""Small helpers: seeding, logging, JSON/YAML I/O and config handling."""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import yaml


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def makedirs(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Tee:
    """Duplicate stdout to a log file."""

    def __init__(self, path, mode="a"):
        self.file = open(path, mode)
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        self.file.close()


# ----------------------------------------------------------------------
# YAML config + argparse
# ----------------------------------------------------------------------
def parse_args_with_config(parser, argv=None):
    """Parse ``argv`` with defaults taken from ``--config`` YAML file(s).

    Precedence (highest first): explicit command-line options, values in the
    config file(s) (later files override earlier ones), ``argparse`` defaults.
    Every key in a config file must correspond to an argument of ``parser``.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", action="append", default=[])
    known, _ = pre.parse_known_args(argv)

    parser.add_argument("--config", action="append", default=[], metavar="YAML",
                        help="YAML file with default values (may be given several times)")
    valid = {a.dest for a in parser._actions}
    defaults = {}
    for path in known.config:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        unknown = sorted(set(cfg) - valid)
        if unknown:
            raise SystemExit(f"{path}: unknown option(s) {unknown}")
        defaults.update(cfg)
    parser.set_defaults(**defaults)
    return parser.parse_args(argv)
