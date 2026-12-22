"""Use the selected per-pool lower and upper settings from the completed comparison."""
# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from argparse import ArgumentParser

from experiments.dual_ppo.joint.improved_dual_per_pool_study import OUTPUT, run
from experiments.dual_ppo.common import POOLS, read_json


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Training rounds must be positive")
    selected = read_json(OUTPUT/"selected_algorithm.json")[args.pool]
    run(args.pool, selected["arm"], selected["stage"], args.device, args.rounds)


if __name__ == "__main__":
    main()
