"""Learn an upper stock-ranking residual with a differentiable Top50 training objective."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

from experiments.dual_ppo.upper.portfolio.upper_active_weight_trial import weights_for
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, mining, portfolio_curve, read, rng_for
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries, compute_proxy
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, HOLD, LAST_YEAR, history_for, period_bounds
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import FIRST_TEST, pass_gate
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import FREQUENCY, targets, xsection

STEPS = 240
SEEDS = (0, 1, 2)
MODES = ("linear", "rank_loss", "portfolio_loss")


def prepare(output):
    for pool in POOLS:
        market = history_for(pool, FIRST_YEAR)
        for year in range(FIRST_YEAR, LAST_YEAR):
            path = output / "stock-cross-sections" / f"{year}-{pool}.npz"
            if path.is_file():
                continue
            first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
            data, raw_y, sections, cap, maturity = [], [], [], [], []
            offset = 0
            for day in range(first, last - HOLD, FREQUENCY):
                active, realized = targets(market, day)
                if active.sum() < 100:
                    continue
                _, extended, _ = xsection(market, day)
                data.append(extended[active].astype("float32"))
                raw_y.append(realized[active].astype("float32"))
                cap_rank = np.asarray(compute_proxy(market.panel._arrays["log_floatcap"][day - 1], active)[active], dtype="float32")
                cap.append(cap_rank)
                maturity.append(str(market.dates[day + HOLD + 1]))
                sections.append((offset, offset + int(active.sum())))
                offset += int(active.sum())
            if not len(sections) or max(maturity) > f"{year}-12-31":
                raise ValueError("Unexpected training-maturity boundary in the Top50 dataset")
            path.parent.mkdir(parents=True, exist_ok=True)
            staging = path.with_suffix(".new.npz")
            np.savez(staging, x=np.concatenate(data), y=np.concatenate(raw_y), cap=np.concatenate(cap),
                     sections=np.asarray(sections), maturity=np.asarray(maturity))
            staging.replace(path)
            print(year, pool, "stock groups", len(sections), flush=True)


class RankResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, values, initial):
        return initial + .35 * self.network(values).flatten()


def sample_books(output, year):
    events = []
    for past in range(FIRST_YEAR, year):
        for pool in POOLS:
            with np.load(output / "stock-cross-sections" / f"{past}-{pool}.npz", allow_pickle=False) as stash:
                if max(stash["maturity"]) >= f"{year}-01-01":
                    raise ValueError("Top50 training label matured after cutoff")
                features, target, cap = (torch.from_numpy(stash[key]) for key in ("x", "y", "cap"))
                for first, last in stash["sections"]:
                    events.append((features[first:last], target[first:last], cap[first:last]))
    return events


def train(events, input_mean, scale, base_weights, seed, tail):
    mining.seed_all(seed)
    model = RankResidual(len(input_mean))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
    rng = rng_for("upper_stock_portfolio", seed)
    losses = []
    for _ in range(STEPS):
        batch = []
        for x, outcome, cap in rng.sample(events, 8):
            baseline = (x[:, :len(base_weights)] @ base_weights).detach()
            baseline = (baseline - baseline.mean()) / baseline.std().clamp_min(.05) * .25
            prediction = model((x - input_mean) / scale, baseline)
            hinge = torch.nn.functional.smooth_l1_loss(prediction - prediction.mean(), outcome)
            if tail:
                threshold = prediction.detach().topk(50).values[-1]
                holding = torch.sigmoid((prediction - threshold) / .08)
                weight = holding / holding.sum().clamp_min(1.)
                cost = .015 * (prediction - baseline).square().mean()
                expected = torch.dot(weight, outcome)
                batch.append(hinge + cost - .55 * expected)
            else:
                batch.append(hinge)
        loss = torch.stack(batch).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Top50 optimization diverged")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model, losses


@torch.inference_mode()
def test(pool, year, style, industries, weights, packing, variants):
    market = history_for(pool, year)
    first, last = period_bounds(market, year, 2)
    tape, benchmark = market.execution(first, last, opening_only=True)
    shape = market.member[first:last + 1].shape
    signals = {name: np.full(shape, np.nan) for name in MODES}
    allocations = {name: np.zeros(shape) for name in MODES}
    for day in range(first, last, HOLD):
        initial, values, members = xsection(market, day)
        x = torch.tensor(values[members], dtype=torch.float32)
        baseline = x[:, :len(weights)] @ weights
        baseline = (baseline - baseline.mean()) / baseline.std().clamp_min(.05) * .25
        cap = market.panel._arrays["log_floatcap"][day - 1]
        sector = industries.at(market.panel.stock_ids, market.dates[day])
        for mode in MODES:
            ranked = np.full(len(members), np.nan)
            if mode == "linear":
                ranked[members] = baseline.numpy()
            else:
                values = (x - packing[0]) / packing[1]
                ranked[members] = torch.stack([model(values, baseline) for model in variants[mode]]).mean(0).numpy()
            signals[mode][day - first] = ranked
            allocations[mode][day - first] = weights_for(ranked, members, cap, sector, style)
    result = {}
    for mode in MODES:
        result[mode] = {}
        for fee, settings in (("standard", BOOK), ("stress", DOUBLE_COST)):
            outcome = portfolio_curve(tape, signals[mode], settings, target_weights=allocations[mode])
            ratio = (1. + outcome["net_return"]) / benchmark[-1]
            drawdown = np.min(benchmark / np.maximum.accumulate(benchmark) - 1.)
            outcome.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                           excess_drawdown=float(max(0., drawdown - outcome["maximum_drawdown"])),
                           benchmark_drawdown=float(drawdown))
            outcome.pop("daily")
            result[mode][fee] = outcome
    return result


def run(output, year):
    torch.set_num_threads(1)
    events = sample_books(output, year)
    x_avg = torch.stack([row[0].mean(0) for row in events]).mean(0)
    scale = torch.sqrt(torch.stack([(row[0] - x_avg).square().mean(0) for row in events]).mean(0)).clamp_min(.05)
    stock = torch.load(output / "stock-ranks" / f"{year}-weights.pt", map_location="cpu", weights_only=True)
    weight = stock["weights"]["linear"].float()
    variants, trace = {}, {}
    for mode in ("rank_loss", "portfolio_loss"):
        agents = [train(events, x_avg, scale, weight, seed, mode == "portfolio_loss") for seed in SEEDS]
        variants[mode], trace[mode] = zip(*agents, strict=True)
    scope = read(output / "active-weight-runs" / f"{year}.json")
    mining.save_torch(output / "soft-top50" / f"{year}-weights.pt", {
        "latest_label": stock["scope"]["latest_label"], "year": year, "locks": scope["locked"], "normalization": (x_avg, scale),
        "input_prior": weight, "models": {name: [model.state_dict() for model in agents] for name, agents in variants.items()},
    })
    sectors = Industries()
    results = {}
    for name in POOLS:
        locked = scope["locked"][name]
        result = test(name, year, locked["style"], sectors, weight, (x_avg, scale), variants)
        baseline = scope["test"][name][locked["baseline"]]
        for fee in ("standard", "stress"):
            baseline[fee] = dict(baseline[fee], active_log_return=float(np.log1p(baseline[fee]["relative_excess"])),
                                 excess_drawdown=max(0., result["linear"][fee]["benchmark_drawdown"] - baseline[fee]["maximum_drawdown"]))
        for row in result.values():
            row["passed"] = pass_gate(row["standard"], baseline["standard"], row["stress"], baseline["stress"])
        results[name] = result
        print("soft top50", year, name, {mode: round(row["standard"]["relative_excess"], 4) for mode, row in result.items()}, flush=True)
    mining.save_json(output / "soft-top50" / f"{year}.json", {"year": year, "episodes": len(events),
                                                           "locked": scope["locked"], "test": results, "losses": trace})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, choices=range(FIRST_TEST, LAST_YEAR + 1))
    args = parser.parse_args()
    if args.year is None:
        prepare(args.output)
    else:
        run(args.output, args.year)
