"""Audit candidate opportunity using unlabelled DeepSeek responses, not the selected library."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from experiments.dual_ppo.upper.data.upper_basis_invariant import independent_of_valuation, starting_formulas
from experiments.dual_ppo.upper.count.upper_cardinality_trial import GATES, POOLS, RISK_TOLERANCE, History, PortfolioBook, mining, nested_menu, read, rng_for
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory, period_bounds
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import inputs, realized
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ROOT
from single_factor.hierarchical.selection.evaluation import daily_correlation

RESPONSES = ROOT / "var/experiments/csi_seed_library_2025_2026"
MAX_BANK = 3000
SLOTS = 26
PLACEHOLDER = re.compile(r"\bw[123]\b")


def unlabelled(grammar):
    categories = defaultdict(set)
    for folder in (RESPONSES / "responses", RESPONSES / "expanded/responses"):
        for name in sorted(folder.glob("batch_*.json")):
            batch = read(name)
            if batch.get("anchor_expansions"):
                continue
            for item in batch["factors"]:
                expression = item.get("expression") if isinstance(item, dict) else item
                if isinstance(expression, str) and "anchor" not in expression:
                    categories[batch["category"]].add("".join(expression.split()))
    queues = {}
    for name, unique in sorted(categories.items()):
        draws = sorted(unique)
        rng_for("raw_bank_candidates", name).shuffle(draws)
        queues[name] = deque(draws)
    windows = sorted(set(grammar.windows) - {1})
    bank, identities = [], set()
    while queues and len(bank) < MAX_BANK:
        for category in tuple(queues):
            choices = queues[category]
            if not choices:
                del queues[category]
                continue
            raw = choices.popleft()
            rng = rng_for("raw_template_windows", raw)
            lengths = rng.sample(windows, min(3, len(windows)))
            substitutions = {f"w{index}": value for index, value in enumerate(sorted(lengths), 1)}
            expression = PLACEHOLDER.sub(lambda match: str(substitutions.get(match[0], match[0])), raw)
            try:
                tree = grammar.parse(expression)
            except (KeyError, ValueError, TypeError, SyntaxError):
                continue
            if tree.id not in identities and independent_of_valuation(tree):
                bank.append((category, tree))
                identities.add(tree.id)
                if len(bank) == MAX_BANK:
                    break
    if len(bank) < 512:
        raise ValueError("Too few historically defensible raw expressions")
    return bank


def passes_pearson_gate(evaluator, tree):
    """Skip exact rank calculation only when an earlier mandatory gate is already false."""
    grammar = evaluator.grammar
    try:
        compiled = grammar.compile(tree)
        search_center = None
        for name in ("search", "fit"):
            panel = evaluator.panels[name]
            raw = compiled.evaluate(panel.panel).detach().cpu().numpy().astype(float)
            if raw.shape != panel.target.shape:
                return False
            if panel.membership is not None:
                raw[~panel.membership] = np.nan
            ic = daily_correlation(raw, panel.target)
            observed = ic[np.isfinite(ic)]
            if not len(observed):
                return False
            center = float(observed.mean())
            if name == "search":
                coverage = (np.isfinite(raw) & panel.mask).sum() / max(panel.mask.sum(), 1)
                spread = float(observed.std(ddof=0))
                if (np.isinf(raw).any() or abs(center) < GATES["ic"] or spread <= 0.
                        or abs(center) / spread < GATES["icir"] or coverage < GATES["coverage"]):
                    return False
                search_center = center
            else:
                direction = 1 if center >= 0. else -1
                if direction * search_center <= 0.:
                    return False
                evaluator.directions[tree.id] = direction
                return True
    except (ValueError, RuntimeError, FloatingPointError, IndexError, KeyError):
        return False


def candidate_rank(evaluator, bank, published_period, limit):
    eligible, steps = [], Counter()
    by_identity = {tree.id: category for category, tree in bank}
    curated = [(by_identity.get(tree.id, "curated"), tree) for tree in starting_formulas(evaluator.grammar)]
    # Sample independently from the raw catalogue, so no formula receives probability because it passed later labels.
    by_category = defaultdict(list)
    for category, tree in bank:
        by_category[category].append(tree)
    sampled = []
    for name in sorted(by_category):
        choices = by_category[name]
        quota = max(1, min(len(choices), limit // len(by_category)))
        sampled.extend((name, tree) for tree in rng_for("raw_historical_draw", name, published_period).sample(choices, quota))
    seen = set()
    for category, tree in (*sampled, *curated):
        if tree.id in seen or not independent_of_valuation(tree):
            continue
        seen.add(tree.id)
        if not passes_pearson_gate(evaluator, tree):
            continue
        candidate, accepted = evaluator.assess(tree, "raw_" + str(len(seen)))
        if not accepted:
            continue
        steps["search_pass"] += 1
        validation = evaluator.directed_metrics(tree, "validation", candidate.direction)
        if validation.get("error") or validation["invalid_values"]:
            continue
        left = np.array([candidate.search_metrics[key] for key in GATES])
        right = np.array([validation[key] for key in GATES])
        if not np.isfinite(right).all() or right[-1] < GATES["coverage"]:
            continue
        # Normalize each metric once and place the majority weight on the worse of the two mature windows.
        threshold = np.fromiter(GATES.values(), dtype=float)
        scaled = np.clip(np.stack((left, right)) / threshold, -2., 4.)
        score = float(np.mean(.75 * scaled.min(0) + .25 * scaled.mean(0)))
        eligible.append((score, category, candidate, validation))
    roster, info, norms = [], [], []
    family_counts = Counter()
    for score, category, candidate, valid in sorted(eligible, key=lambda entry: (-entry[0], entry[2].tree.id)):
        if family_counts[category] >= 5 or any(row.signal_hash == candidate.signal_hash for row in roster):
            continue
        signal = evaluator.segment(candidate.tree, "search")[1].reshape(-1).astype("float32")
        size = np.linalg.norm(signal)
        if size <= 0.:
            continue
        signal /= size
        if norms and max(abs(float(signal @ old)) for old in norms) >= .985:
            continue
        roster.append(candidate)
        norms.append(signal)
        family_counts[category] += 1
        info.append(dict(id=candidate.tree.id, formula=candidate.tree.text(), direction=candidate.direction, category=category,
                         known_score=score, search={key: candidate.search_metrics[key] for key in GATES},
                         validation={key: valid[key] for key in GATES}))
        if len(roster) == SLOTS:
            break
    return roster, info, {**steps, "searched": len(seen), "categories": dict(family_counts)}


def combined_outcomes(book, groups):
    return [{"group": group, "standard": book.score(group), "stress": book.score(group, stressed=True)} for group in groups]


def count_positive(rows):
    two_costs = [row for row in rows if all(row[fee]["relative_excess"] > 0. for fee in ("standard", "stress"))]
    usable = [row for row in two_costs
              if all(row[fee]["net_return"] > 0. and row[fee]["excess_drawdown"] <= RISK_TOLERANCE
                     for fee in ("standard", "stress"))]
    return dict(total=len(rows), positive_both_costs=len(two_costs), positive_net_with_risk=len(usable))


@torch.inference_mode()
def run(source, output, checkpoint, years, budget):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    grammar = mining.Grammar(**config["grammar"])
    config.update(device="cpu", signal_cache_size=18)
    config["reward"]["thresholds"] = list(GATES.values())
    bank = unlabelled(grammar)
    mining.save_json(output / "unscreened-catalogue.json",
                     [dict(category=category, id=tree.id, expression=tree.text()) for category, tree in bank])
    print("Raw expression catalogue", len(bank), dict(Counter(category for category, _ in bank)), flush=True)
    for year in years:
        for pool in POOLS:
            path = output / f"{year}-{pool}.json"
            if path.is_file():
                continue
            market = RecentHistory(pool, config["lookback"], aligned=True) if year >= 2026 else History(pool, config["lookback"])
            first, last = period_bounds(market, year, 2)
            evaluator, timing = market.make(grammar, config, first, last, with_feedback=False)
            if timing["validation"]["label_end"] >= str(market.dates[first]):
                raise ValueError("Candidate threshold crossed the trading period")
            roster, info, stages = candidate_rank(evaluator, bank, (year, pool), budget)
            period = market.calendar(first, last)
            if len(roster) < 5:
                mining.save_json(path, dict(year=year, pool=pool, period=period, stages=stages, untradeable=True, roster=info))
                continue
            menus = nested_menu(len(roster), rng_for("raw_bank_combinations", year, pool))
            groups = list(dict.fromkeys(group for options in menus.values() for group in options))
            locked = {size: tuple(range(min(size, len(roster)))) for size in (5, 10, 15, len(roster))}
            mining.save_json(output / f"{year}-{pool}-lock.json",
                             dict(mature_windows=timing, forecast=period, roster=info, groups=groups, controls=locked, stages=stages))
            book = PortfolioBook(market, grammar, SimpleNamespace(roster=roster), first, last)
            counterfactual = combined_outcomes(book, groups)
            controls = {str(n): combined_outcomes(book, [group])[0] for n, group in locked.items()}
            existing = realized(source, inputs(source, year, 2, pool))
            previous = [{"standard": left, "stress": right} for left, right in
                        zip(existing["standard"]["groups"], existing["stress"]["groups"], strict=True)]
            report = dict(year=year, pool=pool, period=period, search=stages, roster=len(roster),
                          previous_opportunity=count_positive(previous), opportunity=count_positive(counterfactual),
                          controls=controls, combinations=counterfactual)
            mining.save_json(path, report)
            print(year, pool, stages["searched"], len(roster), report["previous_opportunity"], report["opportunity"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--years", type=int, nargs="+", default=(2025, 2026))
    parser.add_argument("--budget", type=int, default=900)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint, args.years, args.budget)
