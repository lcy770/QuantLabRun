"""Source identity for a new joint run. Never rewrite a frozen protocol."""
from hashlib import sha256

from .paths import EXPERIMENT_ROOT, ROOT


def source_manifest():
    """Hash all production Python sources with repo-relative POSIX paths.

    Files are keyed by their real package path (not basename) because the
    refactor introduced same-named modules such as generation/models.py and
    selection/models.py. Tests are excluded from the identity manifest.
    """
    files = (p for folder in (EXPERIMENT_ROOT, ROOT / "single_factor/hierarchical")
             for p in folder.rglob("*.py") if "tests" not in p.relative_to(folder).parts)
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
