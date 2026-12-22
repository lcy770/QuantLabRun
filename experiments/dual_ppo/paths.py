"""Resolve experiment assets independently of the process working directory."""
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parent
ROOT = EXPERIMENT_ROOT.parents[1]
LANGUAGE_ASSETS = EXPERIMENT_ROOT / "assets/language_guidance"


def experiment_source(filename):
    """Resolve a script by basename for historical manifests and code fingerprints.

    The migration moved scripts into subpackages without rewriting old protocol
    entries, so basename lookup is intentional. Ambiguous or missing names fail
    loudly instead of silently choosing an arbitrary file.
    """
    matches = list(EXPERIMENT_ROOT.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected one source for {filename}, found {matches}")
    return matches[0]
