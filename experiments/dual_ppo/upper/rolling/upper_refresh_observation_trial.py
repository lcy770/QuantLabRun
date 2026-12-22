"""Adapt upper decisions during the trading window without increasing search attempts."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.data.upper_bridge_ablation import unpack
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, GATES, POOLS, History, build_menu, menu_features, mining, normalize, portfolio_curve, read, rng_for
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import METRICS, average, beats
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, baseline, inputs, realized

ARMS = ("fixed", "refresh_observation", "refresh_direction", "confirmed_direction")


class Replay:
    def __init__(self, market, grammar, config, record, encoder, models):
        self.market = market
        self.record = record
        period = record["outcome_calendar"]
        self.first, self.last = market.bounds(period["start"], period["end"])
        self.config, self.grammar, self.encoder, self.models = config, grammar, encoder, models
        self.execution, self.index = market.execution(self.first, self.last, opening_only=True)
        self.dd = np.min(self.index / np.maximum.accumulate(self.index) - 1.)
        self.member = market.member[self.first:self.last + 1]
        self.trees = [grammar.parse(row["formula"]) for row in record["roster"]]
        self.groups = [tuple(group) for group in record["groups"]]
        self.blocks = {int(size): options for size, options in record["blocks"].items()}
        self.initial_directions = np.asarray([row["direction"] for row in record["roster"]])
        if [tree.id for tree in self.trees] != [row["id"] for row in record["roster"]]:
            raise ValueError("Locked candidate expression identity differs")
        panel = market.features(self.first, self.last)
        collected = []
        for tree in self.trees:
            matrix = grammar.compile(tree).evaluate(panel).detach().cpu().numpy()[::BOOK["rebalance_days"]]
            signal, valid, _ = normalize(matrix, self.member[::BOOK["rebalance_days"]])
            collected.append(np.where(valid, signal, np.nan).astype("float32"))
        self.signals = np.stack(collected)
        self.decisions = {arm: [] for arm in ARMS}

    def refreshed(self, date):
        market, record = self.market, self.record
        identifier = (record["year"], record["pool"]) if record["half"] == 2 else (record["year"], record["pool"], 1)
        evaluator, windows = market.make(self.grammar, self.config, date, self.last, with_feedback=False)
        maturity = windows["validation"]["label_end"]
        if maturity >= str(market.dates[date]):
            raise ValueError("Refreshing used immature labels")
        rosters = {arm: [] for arm in ARMS[1:]}
        for index, tree in enumerate(self.trees):
            candidate, valid = evaluator.assess(tree, f"refresh-{index}")
            original = int(self.initial_directions[index])
            pinned = replace(candidate, direction=original,
                             search_metrics=evaluator.directed_metrics(tree, "search", original))
            rosters["refresh_observation"].append(pinned)
            rosters["refresh_direction"].append(candidate if candidate.direction else pinned)
            confirm = evaluator.directed_metrics(tree, "validation", candidate.direction) if valid else {}
            agree = bool(confirm and not confirm.get("error") and not confirm["invalid_values"]
                         and all(confirm[key] >= minimum for key, minimum in GATES.items()))
            rosters["confirmed_direction"].append(candidate if agree else pinned)
        refreshed = {}
        for name, roster in rosters.items():
            menu = build_menu(evaluator, windows, roster, rng_for("raw_bank_combinations", *identifier))
            if menu.groups != tuple(self.groups):
                raise ValueError("Refreshing changed the action menu")
            copy = dict(record, **menu.serialized())
            direction = np.asarray([item.direction for item in menu.roster])
            refreshed[name] = self.actions(copy), direction, maturity
        return refreshed

    def actions(self, record):
        packing, policies, _ = self.models
        menu = make_state(self.encoder, record, "ppo_formula")
        state = menu_features(menu, packing)
        return [model.choose(state, menu.blocks)[0] for model in policies]

    def predict(self):
        fixed = self.actions(self.record)
        self.dates = []
        for day in range(self.first, self.last, BOOK["rebalance_days"]):
            self.dates.append(str(self.market.dates[day]))
            self.decisions["fixed"].append((fixed, self.initial_directions, self.record["windows"]["validation"]["label_end"]))
            for mode, result in self.refreshed(day).items():
                self.decisions[mode].append(result)
        if any(self.decisions[mode][0][0] != fixed for mode in ARMS):
            raise ValueError("An initially identical decision disagrees after state replay")

    def score(self, schedule):
        signal = np.full(self.member.shape, np.nan)
        for event, (action, direction) in enumerate(schedule):
            members = list(self.groups[action])
            scores = self.signals[members, event] * direction[members, None].astype("float32")
            count = np.isfinite(scores).sum(axis=0)
            ready = np.divide(np.nansum(scores, axis=0), count, out=np.full(len(count), np.nan), where=count > 0)
            if np.count_nonzero(np.isfinite(ready)) >= BOOK["top_k"]:
                signal[event * BOOK["rebalance_days"]] = ready
        report = {}
        for tag, settings in (("standard", BOOK), ("stress", DOUBLE_COST)):
            row = portfolio_curve(self.execution, signal, settings)
            ratio = (1. + row["net_return"]) / self.index[-1]
            row.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                       excess_drawdown=float(max(0., self.dd - row["maximum_drawdown"])))
            report[tag] = {name: row[name] for name in METRICS}
        return report

    def results(self, key, placebo=False):
        events = self.decisions[key]
        rng = rng_for("same_count_refreshed_reference", self.record["id"])
        run = []
        for index in range(len(events[0][0])):
            schedule = [(chosen[index], direction) for chosen, direction, _ in events]
            if not placebo:
                run.append(self.score(schedule))
                continue
            for _ in range(4):
                run.append(self.score([(rng.choice(self.blocks[len(self.groups[chosen])]), direction)
                                       for chosen, direction in schedule]))
        return {tag: average([row[tag] for row in run]) for tag in ("standard", "stress")}


@torch.inference_mode()
def run(source, output, checkpoint, start, end):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    config.update(device="cpu", signal_cache_size=24)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    encoder = FactorStructure(grammar)
    for year in range(start, end + 1):
        target = output / f"{year}.json"
        if target.is_file() and all(set(pool["test"]) == set(ARMS) for pool in read(target)["pools"].values()):
            continue
        path = source / "experiments" / f"{year}-formula-ppo-weights.pt"
        if not path.is_file():
            break
        trained = torch.load(path, map_location="cpu", weights_only=True)
        if not all(int(item[:4]) < year for item in trained["scope"]["books"]):
            raise ValueError("A refreshed policy uses future training episodes")
        models = unpack({"ppo_formula": trained["models"]["ppo_formula"]}, structure=True)["ppo_formula"]
        books = {}
        for pool in POOLS:
            market = (RecentHistory(pool, config["lookback"], aligned=True) if year > LAST_YEAR
                      else History(pool, config["lookback"]))
            record = inputs(source, year, 2, pool)
            if not record.get("raw_catalogue_budget"):
                raise ValueError("The matched experiment requires the same raw-response candidate menu")
            replay = Replay(market, grammar, config, record, encoder, models)
            replay.predict()
            outcomes = realized(source, record)
            reference = {tag: baseline(outcomes[tag], trained["scope"]["baseline"]) for tag in ("standard", "stress")}
            test = {mode: replay.results(mode) for mode in ARMS}
            rerun = read(source / "experiments" / f"{year}-formula-ppo.json")["second_half"][pool]
            if abs(test["fixed"]["standard"]["relative_excess"] - rerun["standard"]["ppo_formula"]["relative_excess"]) > .0015:
                raise ValueError("The unchanged policy or the standardized signal differs during replay")
            placebo = {mode: replay.results(mode, placebo=True) for mode in ARMS[1:]}
            gate = {mode: dict(simple=beats(test[mode], reference), same_count=beats(test[mode], placebo[mode]),
                               beats_fixed=beats(test[mode], test["fixed"])) for mode in ARMS[1:]}
            books[pool] = dict(period=record["outcome_calendar"], test=test, baseline=reference, matched=placebo, gate=gate,
                               decision_dates=replay.dates, selections=replay.decisions, factor_count=len(replay.trees))
            print(year, pool, {mode: round(100. * row["standard"]["relative_excess"], 2) for mode, row in test.items()},
                  gate, flush=True)
        mining.save_json(target, dict(year=year, pools=books))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=FIRST_TEST)
    parser.add_argument("--end", type=int, default=LAST_YEAR + 1)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint, args.start, args.end)
