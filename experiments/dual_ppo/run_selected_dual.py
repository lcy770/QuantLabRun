"""Use the selected per-pool lower and upper settings from the completed comparison."""
from argparse import ArgumentParser

from improved_dual_per_pool_study import OUTPUT, run
from strict_coverage_study import POOLS, read_json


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
