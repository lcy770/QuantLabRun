"""Read trusted training objects from before or after the package migration."""
import torch

from . import legacy_pickle


def load_checkpoint(path, *, map_location=None):
    """Load a trusted training checkpoint, remapping module paths from before the package move.

    `weights_only=False` is intentional because these checkpoints contain optimizer
    and protocol objects. Only load files produced by this project.
    """
    return torch.load(path, map_location=map_location, weights_only=False, pickle_module=legacy_pickle)
