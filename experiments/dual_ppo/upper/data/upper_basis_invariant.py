"""Conservative scale-independence check for upper-layer factor formulas."""
from functools import lru_cache
from itertools import zip_longest

from experiments.dual_ppo.evaluation.walk_forward_selector_trial import rng_for

PRICE = {"open", "high", "low", "close"}
KEEP = {"abs", "reverse", "ts_mean", "ts_std", "delay", "delta"}
EQUAL = {"add", "sub", "max", "min"}
VALUATION_FIELDS = {"earnings_yield", "book_to_price", "sales_to_price", "cashflow_to_price", "dividend_yield",
                    "log_mcap", "log_floatcap", "free_float_ratio"}


@lru_cache(maxsize=8192)
def exponent(tree):
    """Degree under one stock's constant price multiplier and inverse volume multiplier."""
    symbol = tree.symbol
    if symbol in PRICE:
        return 1
    if symbol == "volume":
        return -1
    if symbol.startswith("pct_") and symbol.removeprefix("pct_") in PRICE | {"volume"}:
        return None
    if not tree.children:
        return 0
    powers = [exponent(child) for child in tree.children if child.symbol != "window"]
    if None in powers or not powers:
        return None
    if symbol in KEEP:
        return powers[0]
    if symbol in EQUAL:
        return powers[0] if len(set(powers)) == 1 else None
    if symbol == "div":
        return powers[0] - powers[1]
    if symbol in ("mul", "ts_covariance"):
        return sum(powers)
    if symbol == "ts_var":
        return 2 * powers[0]
    if symbol in ("sign", "ts_rank", "ts_corr"):
        return 0
    if symbol == "log" and powers[0] == 0:
        return 0
    return None


def invariant(tree):
    return exponent(tree) == 0


@lru_cache(maxsize=8192)
def uses_valuation(tree):
    name = tree.symbol.removeprefix("pct_")
    return name in VALUATION_FIELDS or any(uses_valuation(child) for child in tree.children)


def independent_of_valuation(tree):
    return invariant(tree) and not uses_valuation(tree)


def starting_formulas(grammar):
    families = []
    for fields in (
        ("earnings_yield", "book_to_price", "sales_to_price", "cashflow_to_price", "dividend_yield"),
        ("return_on_assets", "gross_margin", "operating_margin", "asset_turnover", "free_cashflow_to_assets"),
        ("cash_to_assets", "liabilities_to_assets", "current_ratio", "operating_cash_to_assets", "free_float_ratio"),
        ("daily_return", "gap_return", "relative_range", "close_location", "TurnoverRate"),
        ("log_mcap", "log_floatcap", "pct_amount", "pct_volume", "pct_TurnoverRate"),
        ("volume", "close", "open", "high", "low"),
    ):
        expressions = []
        for field in fields:
            expressions.extend([field, *(f"ts_mean({field},{days})" for days in (5, 20)),
                                f"delta({field},20)", f"ts_std({field},20)", f"ts_rank({field},20)"])
            if field in PRICE or field == "volume":
                expressions.extend(f"div({field},delay({field},{days}))" for days in (5, 10, 20, 40))
        parsed = []
        for formula in expressions:
            try:
                tree = grammar.parse(formula)
            except (ValueError, TypeError):
                continue
            if invariant(tree):
                parsed.append(tree)
        families.append(parsed)
    starters, ids = [], set()
    for row in zip_longest(*families):
        for tree in row:
            if tree is not None and tree.id not in ids:
                starters.append(tree)
                ids.add(tree.id)
    rng = rng_for("upper_invariant_grammar")
    for _ in range(2000):
        if len(starters) >= 192:
            break
        tree = grammar.sample(rng, exclude=ids)
        ids.add(tree.id)
        if invariant(tree):
            starters.append(tree)
    if len(starters) < 192:
        raise ValueError("The active grammar cannot supply enough scale-independent candidates")
    return starters
