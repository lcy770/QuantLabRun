"""Use strictly later validation books to accept or reject PPO fine-tuning."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import RISK, RISK_TOLERANCE, CountPortfolioPPO, menu_features, mining, objective, read
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, POOLS, as_menu, assess, inputs, realized

WARM = "full_labels"
TUNED = "full_labels_ppo"


def better(arms):
    standard = arms["standard"]
    stress = arms["stress"]
    return (objective(standard[TUNED], RISK) > objective(standard[WARM], RISK) + 1e-12
            and objective(stress[TUNED], RISK) > objective(stress[WARM], RISK) + 1e-12
            and standard[TUNED]["maximum_drawdown"] >= standard[WARM]["maximum_drawdown"] - RISK_TOLERANCE)


@torch.inference_mode()
def run(directory):
    torch.set_num_threads(1)
    for year in range(FIRST_TEST, LAST_YEAR + 1):
        prefix = directory / "experiments"
        frozen = torch.load(prefix / f"{year}-full-label-weights.pt", map_location="cpu", weights_only=True)
        packing = tuple(value.numpy() for value in frozen["packing"])
        modes = {}
        for mode in (WARM, TUNED):
            policies = []
            for weights in frozen["weights"][mode]:
                policy = CountPortfolioPPO(len(packing[0]))
                policy.load_state_dict(weights)
                policies.append(policy)
            modes[mode] = policies
        baseline = frozen["scope"]["baseline"]
        verify = {}
        for pool in POOLS:
            record = inputs(directory, year, 1, pool)
            menu = as_menu(record, False)
            state = menu_features(menu, packing)
            prediction = {mode: [policy.choose(state, menu.blocks)[0] for policy in models] for mode, models in modes.items()}
            verify[pool] = assess(record, realized(directory, record), prediction, baseline)
        chosen_mode = TUNED if all(better(row) for row in verify.values()) else WARM
        locked = read(prefix / f"{year}-full-label-lock.json")
        decisions = {pool: {"ppo_validation_gate": locked["selected"][pool][chosen_mode]} for pool in POOLS}
        mining.save_json(prefix / f"{year}-ppo-gate-lock.json", {"year": year, "selection": chosen_mode, "decisions": decisions})
        test = {}
        for pool in POOLS:
            record = inputs(directory, year, 2, pool)
            test[pool] = assess(record, realized(directory, record), decisions[pool], baseline)
        mining.save_json(prefix / f"{year}-ppo-gate.json", {"year": year, "selection": chosen_mode, "baseline": baseline,
                                                           "first_half": verify, "second_half": test})
        print(year, chosen_mode, {pool: round(test[pool]["standard"]["ppo_validation_gate"]["relative_excess"], 5)
                                   for pool in POOLS}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.directory)
