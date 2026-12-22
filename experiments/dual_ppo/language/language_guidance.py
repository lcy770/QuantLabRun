"""Ground language-derived hypotheses and rewrite plans in the finite factor grammar.

The language model emits abstract programs with semantic field slots. The local
compiler controls concrete fields, windows, types and all executable actions.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from random import Random

from single_factor.hierarchical.expressions.ast import Node, constant_value, walk
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.expressions.rpn import RPNKernel, TokenEdit

from experiments.dual_ppo.lower.subexpression_editor import SubexpressionKernel


# The aliases below describe observable inputs, not return labels. A field can
# belong to several semantic groups. Intersection with the actual pool grammar
# is mandatory, so a plan cannot introduce an unavailable feature.
ROLE_FIELDS = {
    "price": ("open", "close", "high", "low", "ycp"),
    "return": ("daily_return", "gap_return", "intraday_return", "pct_daily_return",
               "pct_gap_return", "relative_vwap"),
    "range": ("relative_range", "pct_relative_range", "close_location", "close_position",
              "pct_close_location", "relative_vwap"),
    "activity": ("TurnoverRate", "pct_TurnoverRate", "volume_ratio_5d", "pct_volume",
                 "pct_amount", "trade_count", "shares_per_trade"),
    "volume": ("volume",),
    "amount": ("amount",),
    "valuation": ("earnings_yield", "earnings_yield_lyr", "sales_yield_ttm", "book_to_price",
                  "sales_to_price", "cashflow_to_price", "operating_cash_yield_ttm", "dividend_yield",
                  "pct_earnings_yield", "pct_book_to_price", "pct_sales_to_price",
                  "pct_cashflow_to_price", "pct_dividend_yield"),
    "profitability": ("return_on_assets", "operating_margin", "gross_margin", "asset_turnover",
                      "net_margin_reported", "pct_return_on_assets", "pct_operating_margin",
                      "pct_gross_margin", "pct_asset_turnover"),
    "balance": ("cash_to_assets", "liabilities_to_assets", "current_ratio", "inventory_to_assets",
                "receivables_to_assets", "pct_cash_to_assets", "pct_liabilities_to_assets",
                "pct_current_ratio"),
    "cashflow": ("operating_cash_to_assets", "capex_to_assets", "free_cashflow_to_assets",
                 "cashflow_to_price", "operating_cash_yield_ttm", "pct_operating_cash_to_assets",
                 "pct_capex_to_assets", "pct_free_cashflow_to_assets", "pct_cashflow_to_price"),
    "size": ("log_mcap", "log_floatcap", "free_float_ratio", "free_float_share_log",
             "days_since_listing", "pct_log_mcap", "pct_log_floatcap", "pct_free_float_ratio"),
    "accounts": ("revenue_reported", "operating_cost_reported", "net_profit_reported",
                 "total_assets_reported", "total_liabilities_reported", "shareholder_equity_reported",
                 "cash_reported", "inventory_reported", "receivables_reported",
                 "net_operating_cashflow", "net_investing_cashflow", "net_financing_cashflow"),
    "liquidity": ("TurnoverRate", "pct_TurnoverRate", "pct_volume", "pct_amount",
                  "volume_ratio_5d", "relative_range", "pct_relative_range", "relative_vwap"),
}
FAMILIES = {
    "momentum": "persistent relative changes, acceleration and competing horizons",
    "reversal": "short-term dislocation and return to recent reference levels",
    "intraday": "price location, overnight gaps and intraday movement",
    "volatility": "risk, dispersion and the stability of recent movements",
    "volume": "trading activity, activity surprises and price-volume relationships",
    "liquidity": "turnover, trading intensity and relative price dislocations",
    "valuation": "relative valuation and persistent changes in value signals",
    "profitability": "operating efficiency and profitability",
    "financial_quality": "balance-sheet resilience and accounting relationships",
    "cashflow": "cash generation, investment and financing",
    "size": "firm size, float and interactions with observable activity",
    "interaction": "interactions across economically distinct field groups",
}
SLOTS = ("x", "y", "z")
WINDOWS = ("ws", "wl")
OPERATORS = ("abs", "sign", "reverse", "log", "add", "sub", "mul", "div", "max", "min",
             "ts_mean", "ts_std", "ts_var", "delay", "delta", "ts_corr", "ts_covariance", "ts_rank")


@dataclass(frozen=True)
class Guide:
    id: str
    kind: str
    family: str
    intent: str
    template: str
    roles: tuple[tuple[str, str], ...]
    applies_to: tuple[str, ...]

    @classmethod
    def from_record(cls, row):
        kind, family = row["kind"], row["family"]
        intent, template = row["intent"].strip(), row["template"].strip()
        roles = tuple(sorted(row["roles"].items()))
        applies_to = tuple(sorted(set(row.get("applies_to", ()))))
        if kind not in ("seed", "edit") or family not in FAMILIES or not intent or not template:
            raise ValueError("Invalid guidance kind, family or natural-language intent")
        if any(slot not in SLOTS or group not in ROLE_FIELDS for slot, group in roles):
            raise ValueError("Unknown semantic field slot")
        if any(group not in ROLE_FIELDS and group != "any" for group in applies_to):
            raise ValueError("Unknown applicability group")
        if kind == "seed" and (not roles or applies_to):
            raise ValueError("Seed guidance must bind fields and have no applicability filter")
        if kind == "edit" and not applies_to:
            raise ValueError("An edit plan must declare the kinds of subexpression it applies to")
        # Reject arbitrary code before any local instantiation.
        expression = ast.parse(template, mode="eval")
        names = {term.id for term in ast.walk(expression) if isinstance(term, ast.Name)}
        functions = {term.func.id for term in ast.walk(expression)
                     if isinstance(term, ast.Call) and isinstance(term.func, ast.Name)}
        if not functions or not functions <= set(OPERATORS):
            raise ValueError("Unknown or missing operator in abstract program")
        if names - functions - set(WINDOWS) - {"anchor"} != {slot for slot, _ in roles}:
            raise ValueError("Role declarations do not match abstract program")
        if ("anchor" in names) != (kind == "edit"):
            raise ValueError("Only edit plans use the anchor slot")
        if not all(isinstance(term, (ast.Expression, ast.Call, ast.Name, ast.Load, ast.Constant, ast.UnaryOp, ast.USub))
                   for term in ast.walk(expression)):
            raise ValueError("Non-DSL syntax in abstract program")
        for term in ast.walk(expression):
            if isinstance(term, ast.Call) and (not isinstance(term.func, ast.Name) or term.keywords):
                raise ValueError("Only positional DSL calls are allowed")
        key = json.dumps([kind, family, ast.dump(expression, include_attributes=False), roles, applies_to],
                         separators=(",", ":"), ensure_ascii=True)
        return cls(sha256(key.encode()).hexdigest()[:20], kind, family, intent, template, roles, applies_to)

    def to_record(self):
        return dict(id=self.id, kind=self.kind, family=self.family, intent=self.intent,
                    template=self.template, roles=dict(self.roles), applies_to=list(self.applies_to))


def read_guides(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["guides"] if isinstance(payload, dict) else payload
    guides = {}
    for row in rows:
        guide = Guide.from_record(row)
        if row.get("id", guide.id) != guide.id:
            raise ValueError("Guide ID does not match the saved plan")
        guides.setdefault(guide.id, guide)
    if not guides:
        raise ValueError("No valid language guides")
    return tuple(guides[key] for key in sorted(guides))


class GuideCompiler:
    """Compile programs with typed field and window slots into legal ASTs."""

    def __init__(self, grammar, guides):
        self.grammar = grammar
        self.fields = {group: tuple(field for field in fields if field in grammar.fields)
                       for group, fields in ROLE_FIELDS.items()}
        compiled = {}
        for guide in guides:
            if all(self.fields[group] for _, group in guide.roles):
                try:
                    compiled[guide] = self._parse(guide)
                except (ValueError, SyntaxError, TypeError):
                    continue
        self.templates = compiled
        self.guides = tuple(compiled)
        if not self.guides:
            raise ValueError("No guidance is compatible with this grammar")

    def _parse(self, guide):
        roles = {slot for slot, _ in guide.roles}
        grammar = self.grammar

        def parse(term, window=False):
            if isinstance(term, ast.Name):
                if window and term.id in WINDOWS:
                    return Node("slot:" + term.id)
                if not window and term.id in roles | {"anchor"}:
                    return Node("slot:" + term.id)
                raise ValueError("Field and window slots cannot be interchanged")
            if isinstance(term, (ast.Constant, ast.UnaryOp)):
                value = ast.literal_eval(term)
                if type(value) not in (int, float):
                    raise ValueError("Expected a numeric literal")
                if window:
                    if type(value) != int or value not in grammar.windows:
                        raise ValueError("Window is outside the grammar")
                    return Node("window", value=value)
                if float(value) not in grammar.constants:
                    raise ValueError("Constant is outside the grammar")
                return Node("constant", value=float(value))
            if window or not isinstance(term, ast.Call) or not isinstance(term.func, ast.Name) or term.keywords:
                raise ValueError("Invalid abstract program")
            name = term.func.id
            if name not in grammar.definitions or len(term.args) != grammar.definitions[name].arity:
                raise ValueError("Operator or arity is outside the grammar")
            return Node(name, tuple(parse(arg, grammar.windowed[name] and i == len(term.args) - 1)
                                    for i, arg in enumerate(term.args)))

        return parse(ast.parse(guide.template, mode="eval").body)

    def tags(self, node):
        fields = {term.symbol for _, term in walk(node)}
        return frozenset(group for group, options in self.fields.items() if fields.intersection(options))

    def relevance(self, guide, tags):
        groups = set(guide.applies_to) if guide.kind == "edit" else {group for _, group in guide.roles}
        return 2 * len(groups.intersection(tags)) + int("any" in groups)

    def ground(self, guide, rng, anchor=None, max_trials=None):
        """Yield unique, reproducibly sampled assignments and legal grounded programs."""
        if (guide.kind == "edit") != (anchor is not None):
            raise ValueError("Edit instantiation needs exactly one anchor binding")
        tree = self.templates[guide]
        referenced = {term.symbol.removeprefix("slot:") for _, term in walk(tree)
                      if term.symbol.startswith("slot:")}
        names = [slot for slot, _ in guide.roles]
        options = [self.fields[group] for _, group in guide.roles]
        for slot in WINDOWS:
            if slot in referenced:
                names.append(slot)
                options.append(tuple(w for w in self.grammar.windows
                                     if (w < max(self.grammar.windows) if slot == "ws" else w > min(self.grammar.windows))))
        total = prod(map(len, options))
        if total == 0:
            return

        def fill(node, values):
            if node.symbol.startswith("slot:"):
                return values[node.symbol.removeprefix("slot:")]
            if not node.children:
                return node
            return Node(node.symbol, tuple(fill(child, values) for child in node.children), node.value)

        indices = rng.sample(range(total), min(total, max_trials) if max_trials is not None else total)
        for index in indices:
            chosen = []
            for values in reversed(options):
                index, offset = divmod(index, len(values))
                chosen.append(values[offset])
            bindings = dict(zip(names, reversed(chosen), strict=True))
            if "ws" in bindings and "wl" in bindings and bindings["ws"] >= bindings["wl"]:
                continue
            fields = [bindings[slot] for slot, _ in guide.roles]
            if len(set(fields)) != len(fields):
                continue
            values = {key: Node("window", value=value) if key in WINDOWS else Node(value)
                      for key, value in bindings.items()}
            if anchor is not None:
                values["anchor"] = anchor
            candidate = fill(tree, values)
            try:
                self.grammar.validate(candidate)
                if candidate.node_count < 3 or constant_value(candidate) is not None:
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            yield candidate, bindings

    def archive(self, size=3000, seed=603):
        """Allocate the same quota to each semantic family, then round-robin plans."""
        if size < len(FAMILIES):
            raise ValueError("Archive size must cover all semantic families")
        by_family = defaultdict(list)
        for guide in self.guides:
            if guide.kind == "seed":
                by_family[guide.family].append(guide)
        result, seen, deficits = [], set(), {}
        for index, family in enumerate(FAMILIES):
            quota = size // len(FAMILIES) + int(index < size % len(FAMILIES))
            sources = [(guide, self.ground(guide, Random(seed_number(seed, guide.id))))
                       for guide in sorted(by_family[family], key=lambda item: item.id)]
            count = 0
            while sources and count < quota:
                active = []
                for guide, source in sources:
                    for tree, bindings in source:
                        if tree.id not in seen:
                            break
                    else:
                        continue
                    seen.add(tree.id)
                    result.append(dict(id=tree.id, ast=tree.to_dict(), expression=tree.text(),
                                       guide_id=guide.id, family=family, intent=guide.intent,
                                       bindings=bindings))
                    count += 1
                    active.append((guide, source))
                    if count == quota:
                        break
                sources = active
            if count < quota:
                deficits[family] = quota - count
        return result, deficits


class LanguageGuidedKernel(SubexpressionKernel):
    """A reproducible bounded RPN menu with context-selected language plans."""

    def __init__(self, grammar, guides, *, menu_size=48, conditioned=True):
        super().__init__(grammar, menu_size=menu_size)
        self.compiler = GuideCompiler(grammar, guides)
        self.conditioned = conditioned
        self.native_limit = menu_size // 2

    @lru_cache(maxsize=2048)
    def menu(self, program, path):
        spans, positions = self.analyze(program)
        span = spans[positions[path]]
        node = self.program(program.tokens[span.start:span.stop])
        rng = Random(seed_number("subexpression-menu", program.tokens, path, self.menu_size))
        found = {}

        def add(candidate, origin):
            if candidate != node and candidate not in found and self._legal_replacement(program, path, candidate):
                found[candidate] = origin

        for candidate in self._native_proposals(node, rng):
            if len(found) >= self.native_limit:
                break
            add(candidate, "native")
        if span.summary.dimension is not None and span.summary.fields:
            anchor = self.to_node(node)
            tags = self.compiler.tags(anchor)
            guides = list(self.compiler.guides)
            rng.shuffle(guides)
            if self.conditioned:
                # Sort in a label-free semantic space, and keep a small exploration
                # allocation to guides outside the preferred semantic groups.
                relevant = sorted((guide for guide in guides if self.compiler.relevance(guide, tags)),
                                  key=lambda guide: -self.compiler.relevance(guide, tags))
                other = [guide for guide in guides if not self.compiler.relevance(guide, tags)]
                guides = relevant[:12] + other[:4] + relevant[12:] + other[4:]
            language_limit = min(self.menu_size, len(found) + self.menu_size - self.native_limit)
            # Try at most two candidates per plan on the first pass. Distinct plans
            # contribute before the same plan can occupy more of the menu.
            sources = [(guide, self.compiler.ground(guide, rng, anchor if guide.kind == "edit" else None,
                                                     max_trials=16)) for guide in guides[:24]]
            for _ in range(2):
                for guide, candidates in sources:
                    if len(found) >= language_limit:
                        break
                    before = len(found)
                    for candidate, _ in candidates:
                        add(self.from_node(candidate), "language:" + guide.id)
                        if len(found) > before:
                            break
                if len(found) >= language_limit:
                    break
        if len(found) < self.menu_size:
            for candidate in self._native_proposals(node, rng):
                if len(found) >= self.menu_size:
                    break
                add(candidate, "native")
        if not found:
            for action in RPNKernel._iter_edits(self, program, path, node):
                if action.replacement != node:
                    found[action.replacement] = "native"
                    break
        if not path:
            found[program] = "hold"
        return tuple((TokenEdit(path, span.start, span.stop, item), origin)
                     for item, origin in sorted(found.items(), key=lambda item: self.text(item[0])))

    def action_guide(self, program, action):
        origin = self.action_origin(program, action)
        if not origin.startswith("language:"):
            return None
        return next(guide for guide in self.compiler.guides if guide.id == origin.split(":", 1)[1])


def attach_language_menu(editor, guides, menu_size=48, *, conditioned=True):
    kernel = LanguageGuidedKernel(editor.grammar, guides, menu_size=menu_size, conditioned=conditioned)
    editor.edit_kernel = editor.actor_encoder.kernel = editor.critic_encoder.kernel = kernel
    return editor
