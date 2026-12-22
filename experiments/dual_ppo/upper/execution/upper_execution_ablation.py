"""Separate upper factor selection from stock-level exposure and execution."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, POOLS, RISK_TOLERANCE, History, PortfolioBook, mining, portfolio_curve, read
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import inputs
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ROOT

METHODS = ("baseline", "all_members", "structured_ppo", "structured_ridge")
EXECUTION = ("top50", "size_matched", "sector_size_matched")


class Industries:
    def __init__(self):
        home = ROOT / "var/csi_history_audit/company"
        announced = pd.read_parquet(home / "point_in_time/industry_exchange.parquet",
                                    columns=["ID", "CompanyCode", "raw_row", "available_trade_date"])
        names = pd.read_parquet(home / "shards/industry_exchange/all.parquet",
                               columns=["ID", "CompanyCode", "Standard", "FirstIndustryCode", "InsertTime"])
        names["raw_row"] = np.arange(len(names))
        names = names[names.Standard.eq(28)].dropna(subset=["FirstIndustryCode"])
        events = announced.merge(names, on=["raw_row", "ID", "CompanyCode"], validate="one_to_one")
        if len(events) != len(names):
            raise ValueError("Published industry events do not align to raw table rows")
        events["available_trade_date"] = pd.to_datetime(events["available_trade_date"])
        local = pd.to_datetime(events["InsertTime"], utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        events["insert_date"] = local.dt.normalize() + pd.Timedelta(days=1)
        events["date"] = events[["available_trade_date", "insert_date"]].max(axis=1)
        events = events.dropna(subset=["date", "CompanyCode"]).sort_values(["date", "InsertTime", "ID"])
        self.events = {int(company): (v["date"].to_numpy(dtype="datetime64[D]"), v["FirstIndustryCode"].astype(str).to_numpy())
                       for company, v in events.groupby("CompanyCode", sort=False)}
        self.memberships = {}

    def companies(self, year):
        if year not in self.memberships:
            files = [ROOT / "var" / name / "membership" / f"{year}.parquet" for name in POOLS]
            frames = [pd.read_parquet(path, columns=["security_id", "company_id"]) for path in files]
            pairs = pd.concat(frames).dropna().drop_duplicates()
            if pairs.duplicated("security_id").any():
                raise ValueError(f"Conflicting issuer mapping in {year}")
            self.memberships[year] = dict(zip(pairs.security_id.astype(str), pairs.company_id.astype(int), strict=True))
        return self.memberships[year]

    def at(self, security_ids, date):
        year = int(str(date)[:4])
        issuers = self.companies(year)
        sectors = []
        for identity in security_ids:
            event = self.events.get(issuers.get(identity))
            if event is None:
                sectors.append("unknown")
                continue
            days, codes = event
            index = days.searchsorted(date, side="right") - 1
            sectors.append(str(codes[index]) if index >= 0 else "unknown")
        return np.array(sectors)


def bins(cap, member, groups):
    common = np.flatnonzero(member & np.isfinite(cap))
    result = np.full(len(cap), groups, dtype=int)
    if len(common):
        indices = common[np.argsort(cap[common], kind="stable")]
        result[indices] = np.minimum(groups - 1, np.arange(len(indices)) * groups // len(indices))
    return result


def strata(signal, keys, proxy, total):
    eligible = np.isfinite(signal)
    if not eligible.any():
        return np.empty(0, dtype=int)
    labels, memberships = np.unique(keys, return_inverse=True)
    capacity = np.bincount(memberships[eligible], minlength=len(labels))
    if capacity.sum() <= total:
        return np.flatnonzero(eligible)
    mass = np.bincount(memberships, weights=proxy, minlength=len(labels))
    if not mass.sum():
        mass = capacity.astype(float)
    desired = total * mass / mass.sum()
    quota = np.minimum(np.floor(desired).astype(int), capacity)
    for _ in range(total - quota.sum()):
        allowed = quota < capacity
        winner = int(np.argmax(np.where(allowed, desired - quota, -np.inf)))
        quota[winner] += 1
    selected = []
    for index, number in enumerate(quota):
        if number:
            group = np.flatnonzero(eligible & (memberships == index))
            selected.extend(group[np.lexsort((group, -signal[group]))[:number]].tolist())
    return np.asarray(selected, dtype=int)


def compute_proxy(cap, member):
    known = np.isfinite(cap) & member
    if not known.any():
        return member.astype(float) / max(1, member.sum())
    values = np.where(known, cap, np.median(cap[known]))
    weights = np.where(member, np.exp(values - np.max(values[member])), 0.)
    return weights / weights.sum()


class ExposureBook(PortfolioBook):
    def __init__(self, market, grammar, menu, first, last, industries):
        super().__init__(market, grammar, menu, first, last)
        ids = market.panel.stock_ids
        self.exposure = []
        for index in range(first, last + 1, BOOK["rebalance_days"]):
            member = market.member[index]
            cap = np.asarray(market.panel._arrays["log_floatcap"][index - 1], dtype=float)
            sector = industries.at(ids, market.dates[index])
            big = bins(cap, member, 5)
            coarse = bins(cap, member, 3).astype(str)
            labels = np.char.add(np.char.add(sector, "-"), coarse)
            weights = compute_proxy(cap, member)
            self.exposure.append((cap, sector, big, labels, weights, member))

    def risk_score(self, members, mode, stress=False):
        signals = self.signals[list(members)]
        count = np.isfinite(signals).sum(axis=0)
        combined = np.divide(np.nansum(signals, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
        ranked = np.full(self.signal_shape, np.nan)
        deviations, stock_sizes, size_cov, sector_cov = [], [], [], []
        for day, axis, universe in zip(range(0, self.signal_shape[0], BOOK["rebalance_days"]), combined, self.exposure, strict=True):
            cap, sector, size, cross, weights, member = universe
            if mode == "top50":
                valid = np.flatnonzero(np.isfinite(axis))
                chosen = valid[np.lexsort((valid, -axis[valid]))[:BOOK["top_k"]]]
                ranked[day] = axis
            else:
                chosen = strata(axis, size if mode == "size_matched" else cross, weights, BOOK["top_k"])
                ranked[day, chosen] = axis[chosen]
            if not len(chosen):
                continue
            sectors, codes = np.unique(sector, return_inverse=True)
            stock = np.bincount(codes[chosen], minlength=len(sectors)) / len(chosen)
            target = np.bincount(codes, weights=weights, minlength=len(sectors))
            deviations.append(float(.5 * np.abs(stock - target).sum()))
            valid = np.isfinite(cap) & member
            if valid.any() and np.isfinite(cap[chosen]).any():
                stock_sizes.append(float(np.nanmean(cap[chosen]) - np.average(cap[valid], weights=weights[valid])))
            size_cov.append(float(np.isfinite(cap[member]).mean()))
            sector_cov.append(float(np.mean(sector[member] != "unknown")))
        result = portfolio_curve(self.execution, ranked, DOUBLE_COST if stress else BOOK)
        result.pop("daily")
        ratio = (1. + result["net_return"]) / self.index[-1]
        result.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                      sector_gap=mean(deviations) if deviations else None, cap_gap=mean(stock_sizes) if stock_sizes else None,
                      cap_coverage=mean(size_cov) if size_cov else None, sector_coverage=mean(sector_cov) if sector_cov else None)
        return result


def test_choices(source, record):
    directory = source / "experiments"
    year, pool = record["year"], record["pool"]
    old = read(directory / f"{year}-decision-lock.json")["baseline"]
    complete = list(range(len(record["roster"])))
    baseline = complete if old == "full" else record["historical_ic"].get(old.removeprefix("ic"), complete)
    actor = read(directory / f"{year}-formula-ppo-lock.json")["decisions"][pool]["ppo_formula"]
    rank = read(directory / f"{year}-marginal-lock.json")["chosen"][pool]["formula_pool_specific"]
    return dict(baseline=[baseline], all_members=[complete], structured_ppo=[record["groups"][index] for index in actor],
                structured_ridge=[record["groups"][index] for index in rank])


@torch.inference_mode()
def run(source, output, checkpoint):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    grammar = mining.Grammar(**config["grammar"])
    industries = Industries()
    for year in (2025, 2024, 2023, 2022, 2021, 2020):
        for pool in POOLS:
            record = inputs(source, year, 2, pool)
            target = output / f"{record['id']}.json"
            if target.is_file():
                continue
            roster = []
            for row in record["roster"]:
                formula = grammar.parse(row["formula"])
                if formula.id != row["id"]:
                    raise ValueError("Frozen formula did not reproduce")
                roster.append(SimpleNamespace(tree=formula, direction=row["direction"]))
            market = History(pool, config["lookback"])
            bounds = market.bounds(record["outcome_calendar"]["start"], record["outcome_calendar"]["end"])
            book = ExposureBook(market, grammar, SimpleNamespace(roster=roster), *bounds, industries)
            choices = test_choices(source, record)
            tested = {mode: {cost: {name: [book.risk_score(members, mode, stress) for members in choices[name]]
                                     for name in METHODS} for cost, stress in (("standard", False), ("stress", True))}
                      for mode in EXECUTION}
            reference = read(source / "experiments" / f"{year}.json")["second_half"][pool]["standard"]["baseline"]
            if abs(reference["relative_excess"] - tested["top50"]["standard"]["baseline"][0]["relative_excess"]) > 1e-8:
                raise ValueError("The ordinary portfolio must reproduce the original execution")
            mining.save_json(target, dict(id=record["id"], year=year, pool=pool, tested=tested))
            print(record["id"], {mode: round(mean(row["relative_excess"] for row in tested[mode]["standard"]["structured_ppo"]), 4)
                                 for mode in EXECUTION}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint)
