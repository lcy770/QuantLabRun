"""Replay the same frozen upper models on native and aligned continuation inputs."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.dual_ppo.evaluation.long_factor_validation import SOURCE as RECENT
from experiments.dual_ppo.upper.count.upper_cardinality_trial import CountPortfolioPPO, menu_features, mining, read
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.data.upper_panel_bridge import verify
from experiments.dual_ppo.upper.rolling.upper_rolling_books import prepare
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import POOLS, as_menu, assess, choices, inputs, realized

YEAR = 2026


def unpack(weight, structure=False):
    packs, models = {}, {}
    for name, entry in weight.items():
        arrays = entry["packing" if structure else "scale"]
        packing = tuple(part.numpy() for part in arrays)
        versions = []
        for stored in entry["weights"]:
            model = CountPortfolioPPO(len(packing[0]))
            model.load_state_dict(stored)
            versions.append(model)
        packs[name] = (packing, versions, None)
        models[name] = entry
    return packs


def structure_actions(record, weights, features):
    output = {}
    for name, (packing, versions, _) in weights.items():
        menu = as_menu(record, False)
        columns = [menu.features, features]
        if name == "ppo_formula_pool":
            columns.append(features * (1. if record["pool"] == "csi300" else -1.))
        import numpy as np
        menu.features = np.column_stack(columns)
        state = menu_features(menu, packing)
        output[name] = [model.choose(state, menu.blocks)[0] for model in versions]
    return output


@torch.inference_mode()
def run(native, output, checkpoint):
    torch.set_num_threads(1)
    for name in POOLS:
        verify(RECENT / name, output, name)
    prepare(checkpoint, output, YEAR, YEAR, aligned_recent=True)
    simple = torch.load(native / "experiments" / f"{YEAR}-weights.pt", map_location="cpu", weights_only=True)
    formula = torch.load(native / "experiments" / f"{YEAR}-formula-ppo-weights.pt", map_location="cpu", weights_only=True)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    encoder = FactorStructure(mining.Grammar(**config["grammar"]))
    regular, structured = unpack(simple["ppo"]), unpack(formula["models"], structure=True)
    ranks = {name: [part.numpy() for part in coeffs] for name, coeffs in simple["ridge"].items()}
    anchor = simple["lock"]["baseline"]
    assert set(simple["lock"]["affected_training"]) == set(formula["scope"]["books"])
    result = {}
    for name in POOLS:
        result[name] = {}
        pool_records = {key: inputs(directory, YEAR, 2, name) for key, directory in (("native", native), ("aligned", output))}
        comparable = [set(row["id"] for row in record["roster"]) for record in pool_records.values()]
        for key, record in pool_records.items():
            decision = choices(record, ranks, regular, simple["lock"]["calibration_margin"])
            decision.update(structure_actions(record, structured, encoder.portfolio_structure(record)))
            mining.save_json(output / f"{name}-{key}-decision-lock.json", {"frozen_anchor": anchor, "selections": decision})
            result[name][key] = assess(record, realized(native if key == "native" else output, record), decision, anchor)
        original = read(native / "experiments" / f"{YEAR}-formula-ppo.json")["second_half"][name]
        assert abs(result[name]["native"]["standard"]["ppo_formula"]["relative_excess"]
                   - original["standard"]["ppo_formula"]["relative_excess"]) < 1e-12
        result[name]["roster_overlap"] = len(comparable[0] & comparable[1])
        print("matched 2026", name, "same factors", result[name]["roster_overlap"],
              {key: {model: round(book["standard"][model]["relative_excess"], 4)
                     for model in ("baseline", "ppo_original", "ppo_formula", "ppo_formula_pool")}
               for key, book in result[name].items() if key != "roster_overlap"}, flush=True)
    mining.save_json(output / "same-weights-ablation.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.native, args.output, args.checkpoint)
