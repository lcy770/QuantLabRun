"""Old object paths can be decoded without authorizing a different protocol."""
import sys
from types import ModuleType

import pytest
import torch

from experiments.dual_ppo.protocol import source_manifest
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint
from single_factor.hierarchical.expressions.ast import Node


def test_old_node_checkpoint(tmp_path, monkeypatch):
    # Simulate a checkpoint written before ast.py moved into expressions/.
    path = tmp_path / "old.pt"
    module = ModuleType("single_factor.hierarchical.ast")
    module.Node = Node
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, module.__name__, module)
        scoped.setattr(Node, "__module__", module.__name__)
        torch.save({"tree": Node("close"), "weights": torch.arange(3)}, path)
    # Plain torch.load must fail because the legacy alias is not registered globally.
    with pytest.raises(ModuleNotFoundError):
        torch.load(path, weights_only=False)
    result = load_checkpoint(path, map_location="cpu")
    assert result["tree"] == Node("close")
    assert torch.equal(result["weights"], torch.arange(3))
    # Loading must not leak a compatibility alias into sys.modules.
    assert module.__name__ not in sys.modules


def test_distinct_source_paths():
    # Same-named modules in different subpackages must remain distinct manifest entries.
    hashes = source_manifest()
    for group in ("generation", "selection"):
        assert f"single_factor/hierarchical/{group}/models.py" in hashes
    assert "experiments/dual_ppo/upper/policy/upper_swap_study.py" in hashes


def test_wrong_checkpoint_identity_is_rejected(tmp_path, monkeypatch):
    from experiments.dual_ppo import redesign_experiment as experiment
    monkeypatch.setattr(experiment, "models", lambda *args: (None, None))
    torch.save({"identity": "old"}, tmp_path / "checkpoint.pt")
    # Changing the source manifest under an old protocol must not resume silently.
    with pytest.raises(ValueError, match="Incompatible checkpoint protocol"):
        experiment.train(tmp_path, {}, {"arm": "persistence"}, None, [])
