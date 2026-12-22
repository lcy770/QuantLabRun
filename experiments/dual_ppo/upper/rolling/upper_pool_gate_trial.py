"""Lock shared versus pool-specific upper PPO using only the first half of each year."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.dual_ppo.upper.data.upper_bridge_ablation import unpack
from experiments.dual_ppo.upper.portfolio_book import POOLS, RISK, menu_features, mining, objective, read
from experiments.dual_ppo.upper.count.upper_count_prior_trial import AnchoredCount
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_report import passed
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, assess, inputs, realized

MODES = ("shared_count", "pool_count", "shared_ppo")


def restore(path, pool):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    pack = payload["pools"][pool]
    state = tuple(item.numpy() for item in pack["packing"])
    models = []
    for weights in pack["models"]:
        variant = AnchoredCount(len(state[0]), payload["context"], weights["prior"].numpy())
        variant.load_state_dict(weights)
        models.append(variant)
    return state, models, None


def act(model, encoder, record):
    packing, networks, _ = model
    menu = make_state(encoder, record, "ppo_formula")
    packed = menu_features(menu, packing)
    return [item.choose(packed, menu.blocks)[0] for item in networks]


def advantage(window, mode):
    return min(objective(result[mode], RISK) -
               max(objective(result[control], RISK) for control in ("baseline", f"random_same_count_{mode}"))
               for result in (window["standard"], window["stress"]))


@torch.inference_mode()
def run(books, shared, local, output, checkpoint):
    torch.set_num_threads(1)
    encoder = FactorStructure(mining.Grammar(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["grammar"]))
    for year in range(FIRST_TEST, LAST_YEAR + 2):
        shared_lock = read(shared / f"{year}-lock.json")
        local_lock = read(local / f"{year}-lock.json")
        structure = torch.load(books / "experiments" / f"{year}-formula-ppo-weights.pt", map_location="cpu", weights_only=True)
        structure_lock = read(books / "experiments" / f"{year}-formula-ppo-lock.json")
        old = structure["scope"]
        if not shared_lock["training"] == local_lock["training"] == old["books"] or any(int(i[:4]) >= year for i in old["books"]):
            raise ValueError("Gated models must have identical chronological training scope")
        anchor = old["baseline"]
        if not shared_lock["baseline"] == local_lock["baseline"] == anchor:
            raise ValueError("All branches must share the identical baseline")
        plain = unpack({"ppo_formula": structure["models"]["ppo_formula"]}, structure=True)["ppo_formula"]
        selected, prepared = {}, {}
        for pool in POOLS:
            models = dict(shared_ppo=plain, shared_count=restore(shared / f"{year}-weights.pt", pool),
                          pool_count=restore(local / f"{year}-weights.pt", pool))
            first = inputs(books, year, 1, pool)
            validation_choices = {mode: act(model, encoder, first) for mode, model in models.items()}
            validation = assess(first, realized(books, first), validation_choices, anchor)
            # Compare each policy with its own matched-count control on the same dates and fees.
            best = max(MODES, key=lambda name: (passed(validation, name), advantage(validation, name)))
            second = inputs(books, year, 2, pool)
            if first["outcome_calendar"]["end"] >= second["outcome_calendar"]["start"]:
                raise ValueError("Gate used an outcome in the test period")
            test = {mode: act(model, encoder, second) for mode, model in models.items()}
            if (test["shared_count"] != shared_lock["decisions"][pool]["bounded_ppo"]
                    or test["pool_count"] != local_lock["decisions"][pool]["bounded_ppo"]
                    or test["shared_ppo"] != structure_lock["decisions"][pool]["ppo_formula"]):
                raise ValueError("Restored policy does not reproduce its original actions")
            selected[pool] = dict(h1=first["outcome_calendar"], choice=best, actions=test[best],
                                  alternatives={mode: dict(passes=passed(validation, mode), advantage=advantage(validation, mode))
                                                for mode in MODES})
            prepared[pool] = second
        mining.save_json(output / f"{year}-lock.json", dict(training=old["books"], baseline=anchor, selection=selected))
        report = {}
        for pool, record in prepared.items():
            choice = selected[pool]
            checks = assess(record, realized(books, record), {"locked": choice["actions"]}, anchor)
            report[pool] = dict(period=record["outcome_calendar"], chosen=choice["choice"],
                                test=checks, passed=passed(checks, "locked"))
            print(year, pool, choice["choice"], round(100. * checks["standard"]["locked"]["relative_excess"], 2),
                  report[pool]["passed"], flush=True)
        mining.save_json(output / f"{year}.json", dict(year=year, pools=report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("books", type=Path)
    parser.add_argument("shared", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.books, args.shared, args.local, args.output, args.checkpoint)
