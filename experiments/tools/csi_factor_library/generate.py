"""Save authenticated DeepSeek formula batches for local factor validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT / "backend"))
from custom_bt.ai_research.llm_client import DeepSeekChatClient

OUTPUT = Path(os.getenv("QL_CSI_FACTOR_OUTPUT", ROOT / "var/experiments/csi_seed_library_2025_2026")).resolve()
CONFIG = Path(os.getenv("QL_CSI_FACTOR_CONFIG", ROOT / "var/experiments/primary_all_stocks_w256_f0cb7c8/protocol/config.json")).resolve()
CATEGORIES = {
    "momentum": "multi-horizon drift, acceleration, persistence, trend quality",
    "reversal": "short-horizon mean reversion, overshoot, exhaustion and snapback",
    "intraday": "body, close location, candle asymmetry, highs and lows",
    "gap": "opening gap, gap fill, overnight/intraday divergence and breakouts",
    "volatility": "realized range, dispersion, compression and shock regimes",
    "downside": "negative tail, downside asymmetry, rebound and downside risk",
    "volume": "share-volume anomalies, accumulation, price-volume confirmation and volume regimes",
    "liquidity": "turnover, volume-normalized impact, illiquidity and resilience",
    "value_traded": "traded-value dynamics, VWAP proxy, turnover-value divergence and activity concentration",
    "relative_strength": "own-history percentile, lagged ranks, rank changes and rank divergence",
    "dependence": "rolling lead-lag correlation, covariance, co-movement and decoupling",
    "interactions": "interaction, monotic and nonlinear regime-dependent signals combining distinct market mechanisms",
}
EXTENDED_CATEGORIES = {
    "momentum":"trend persistence, lag asymmetry and acceleration relative to trading activity",
    "reversal":"overshoot, price reversal, exhaustion, gap fill and short-run mean reversion",
    "intraday":"candlestick shape, gap, close location and directional range",
    "volatility":"range regimes, absolute variability, downside, dispersion and volatility of volatility",
    "volume":"unusual share volume, traded value, liquidity and price-volume confirmation",
    "liquidity":"high versus low turnover, turnover reliability and turnover rank",
    "valuation":"earnings_yield, book_to_price, sales_to_price, cashflow_to_price and dividend_yield",
    "profitability":"return_on_assets, operating_margin, gross_margin and asset_turnover",
    "financial_quality":"cash_to_assets, liabilities_to_assets and current_ratio",
    "cashflow":"operating_cash_to_assets and capex_to_assets relative to profitability, valuation and liquidity",
    "capitalization":"log_mcap, log_floatcap and free_float_ratio with trading activity and balance-sheet ratios",
    "interactions":"cross-mechanism interactions using at least two distinct economic inputs or signal families",
}
EXTENDED_FIELDS = (
    "daily_return","gap_return","relative_range","close_location",
    "earnings_yield","book_to_price","sales_to_price","cashflow_to_price","dividend_yield",
    "return_on_assets","operating_margin","gross_margin","asset_turnover",
    "cash_to_assets","liabilities_to_assets","current_ratio",
    "operating_cash_to_assets","capex_to_assets","log_mcap","log_floatcap","free_float_ratio",
)


def save(path, record):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding="utf8")
    scratch.replace(path)


def generate(start, batches, count, workers, model, templates=False, anchors=(), families=(), percentile_focus=False):
    directory = OUTPUT / "responses"
    directory.mkdir(parents=True,exist_ok=True)
    current = json.loads(CONFIG.read_bytes())["grammar"]
    client = DeepSeekChatClient(os.environ["DEEPSEEK_API_KEY"], model=model,
                                temperature=.95, timeout_seconds=95)
    groups_by_name = EXTENDED_CATEGORIES if "earnings_yield" in current["fields"] else CATEGORIES
    groups = list(families or groups_by_name)

    def batch(index):
        destination = directory / f"batch_{index:04d}.json"
        if destination.exists():
            return
        family = groups[index % len(groups)]
        mechanism = ("levels and relative changes","asymmetric responses","lead-lag and smoothing",
                     "regime interactions","dispersion and rank transformations","conditional behavior",
                     "competing horizons","economic dislocations")[(index // len(groups)) % 8]
        prompt = (
            f"Design {count} distinct predictive A-share daily factor formulas for the category "
            f"{family}: {groups_by_name[family]}. Independent batch {index}, emphasize {mechanism}. "
            "Return a JSON object {\"factors\":[\"expression\", ...]}. No Markdown, no commentary. "
            f"Use precisely the following typed functional DSL: {json.dumps(current)}. "
            "abs/sign/reverse/log are unary; reverse means negation. Rolling functions except "
            "ts_corr/ts_covariance take (expression,window), pair rolling takes (left,right,window). "
            "open/high/low/close are prices, volume is shares, amount is price times shares, "
            "TurnoverRate and constants are dimensionless. add/sub/min/max require matching units. "
            "Use past or contemporaneous values only and make denominators numerically safe. "
            "Avoid repeated AST skeletons with only window/field swaps, inverse or negated copies, "
            "constant or raw price signals, identical paired operands, and trivial wrapper changes. "
            "Vary root and nested topology. Include single-mechanism and two-leg signals, predictive "
            "economics and observable price/flow relationships. Keep all trees within 15 nodes. "
            "Favor dimensionless comparable signals. Example valid syntax "
            "div(sub(close,open),max(sub(high,low),ts_mean(sub(high,low),5))). "
            "Return only the formulas in JSON; performance will be evaluated locally."
        )
        if groups_by_name is EXTENDED_CATEGORIES:
            prompt += (" All extra fields are dimensionless and observable as-of the signal day. "
                       "For fundamentals, avoid delta() or ranks of unchanged daily values as a default; "
                       "use meaningful interactions and rising shareholder/trading activity, not arbitrary noise. "
                       "Consider persistent firm-level signals, regime interactions, stable normalizations, "
                       "and distinct combinations of operating performance, financing and liquidity.")
        if templates:
            prompt += (" This batch permits reusable formulas with rolling windows w1, w2, and w3. "
                       "Each placeholder represents an independently chosen window in [5,10,20,40]. "
                       "Use w1/w2/w3 only as final rolling arguments, never as fields or constants. "
                       "Especially vary algebra, field combinations and operators across items; one item per "
                       "structure. Also include meaningful formulas without placeholders. "
                       "Design distinct templates in which long and short windows change interpretation. "
                       "Example: div(ts_mean(TurnoverRate,w1),max(ts_std(TurnoverRate,w2),ts_std(TurnoverRate,w3))).")
        if anchors:
            prompt += (" Use the dimensionless placeholder anchor exactly once in most proposals. "
                       "It expands to a causal, at most eight-node quantitative reference signal. "
                       "Design formulas that materially vary or condition that reference across this "
                       "batch's economic category. For example mul(anchor,sub(2,ts_rank(relative_range,w1))) "
                       "and ts_corr(anchor,TurnoverRate,w1) are different mechanisms. Keep the outside "
                       "expression within 8 nodes, using the stated DSL. Give genuine alternatives with "
                       "varied algebraic topology, stable denominators, asymmetry, balance-sheet state, "
                       "co-movement, relative change and volatility-adjusted relationships. "
                       "Avoid constant linear rescaling or copying the two examples. Some proposals may "
                       "use a second, distinct mechanism in place of anchor if they fit the category.")
        if percentile_focus:
            prompt += (" Every pct_X is the current-day cross-sectional percentile [0,1] of X, using "
                       "average ties among point-in-time members. Use at least one pct_ field tied to "
                       f"{groups_by_name[family]}. Use anchor as the main signal in most proposals. "
                       "Design several materially distinct mechanisms using positive asymmetric weights, "
                       "contrasting two percentile inputs, capped valuation or size state, relative "
                       "percentiles, time-varying loadings, and interactions with a separate short-term "
                       "market state. A simple example is mul(anchor,add(0.5,pct_cashflow_to_price)), "
                       "but propose diverse transformations across formulas. A naive time-series rank "
                       "of a stale quarterly field is less useful than its provided cross-sectional pct_ field. "
                       "Use no more than 8 outer nodes including anchor, and ensure the emitted names exist. "
                       "Vary input field pairs, arithmetic relationships and rolling structures. "
                       "All pct_ fields are known as of the day.")
        for attempt in range(3):
            try:
                response = client.complete_json(prompt, "You build original quantitative hypotheses in a restricted DSL.")
                factors = response.parsed.get("factors") if isinstance(response.parsed,dict) else None
                if not isinstance(factors,list) or not factors:
                    raise ValueError("empty factors array")
                save(destination, {"batch":index,"category":family,"mechanism":mechanism,"templates":templates,
                    "anchor_expansions":list(anchors),
                    "model":response.model,"usage":response.usage,"request_id":response.raw.get("id"),
                    "finish_reason":response.finish_reason,"factors":factors})
                print(f"batch {index:04d} {family} {len(factors)}",flush=True)
                return
            except (HTTPError, OSError, ValueError) as exc:
                code = getattr(exc,"code",None)
                print(f"batch {index:04d} attempt {attempt+1} {type(exc).__name__} {code or ''}",flush=True)
                if code in (401,402,403) or attempt==2:
                    return
                time.sleep(2 ** attempt * (5 if code==429 else 1))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(batch,i) for i in range(start,start+batches)]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--start",type=int,default=0)
    args.add_argument("--batches",type=int,default=72)
    args.add_argument("--count",type=int,default=80)
    args.add_argument("--workers",type=int,default=12)
    args.add_argument("--model",default="deepseek-flash")
    args.add_argument("--templates",action="store_true")
    args.add_argument("--anchors",type=Path)
    args.add_argument("--families",nargs="+")
    args.add_argument("--percentile-focus",action="store_true")
    options = args.parse_args()
    anchors = json.loads(options.anchors.read_bytes()) if options.anchors else ()
    generate(options.start,options.batches,options.count,options.workers,options.model,options.templates,
             anchors,options.families,options.percentile_focus)
