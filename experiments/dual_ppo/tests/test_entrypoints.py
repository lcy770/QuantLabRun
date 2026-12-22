"""Entry modules must import without a working directory or training data dependency."""
from importlib import import_module

from experiments.dual_ppo.paths import LANGUAGE_ASSETS, experiment_source


def test_entrypoints_and_resource_paths(tmp_path, monkeypatch):
    # Switching away from the repo root catches hidden CWD-dependent imports/resources.
    monkeypatch.chdir(tmp_path)
    for name in ("history_run", "redesign_experiment", "annual_long_train", "language_guided_train",
                 "language_guidance_study", "market_study", "run_selected_dual"):
        import_module(f"experiments.dual_ppo.{name}")
    assert (LANGUAGE_ASSETS / "guides.json").is_file()
    # Historical manifests reference scripts by basename after files moved into subpackages.
    assert experiment_source("upper_swap_study.py").parent.name == "policy"
    assert experiment_source("subexpression_editor.py").parent.name == "lower"
