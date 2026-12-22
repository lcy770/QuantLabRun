"""Collect reusable natural-language guidance with no stock observations or labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from http.client import IncompleteRead
import os
from time import sleep
from pathlib import Path
from urllib.error import HTTPError, URLError

from custom_bt.ai_research.llm_client import DeepSeekChatClient
from single_factor.hierarchical.runtime.io import save_json
from experiments.dual_ppo.language.language_guidance import FAMILIES, OPERATORS, ROLE_FIELDS, Guide


SYSTEM = (
    "You translate economic hypotheses and editing instructions into abstract typed "
    "program plans. Bind semantic roles to placeholders, never use security observations, "
    "prices, future returns, actual security codes, or proprietary data. Return JSON."
)
SCHEMA = (
    "Allowed semantic field groups: " + ", ".join(ROLE_FIELDS) + ". "
    "Use placeholders x, y, z only; roles maps each used field placeholder to one field group. "
    "The local compiler binds a placeholder to an available field in that group. "
    "All field groups except price (price units), volume (shares) and amount (price times shares) "
    "are treated as dimensionless by this grammar. Use matching units for add, sub, min, max. "
    "Allowed operators: " + ", ".join(OPERATORS) + ". "
    "Unary abs/sign/reverse/log take one expression, binary arithmetic takes two expressions. "
    "ts_mean/ts_std/ts_var/delay/delta/ts_rank take (expression, window); "
    "ts_corr/ts_covariance take (left,right,window). "
    "Windows may be integer 1, 5, 10, 20, 40 or placeholders ws (short) and wl (long), "
    "only in the final argument of rolling operations. Constants are -1,-0.5,0,0.5,1,2. "
    "Abstract programs use function-call notation and at most 15 tree nodes before anchor "
    "expansion. No code, additional operators, field names, or literal future observations. "
    "For kind seed, use at least one role and no anchor; applies_to must be []. "
    "For kind edit, include the entire current subexpression as anchor, possibly repeated, and "
    "specify applies_to as semantic field groups, or ['any'] when generally applicable. "
    "The natural-language intent must describe the actual transformation accurately. "
    "An item is {kind, family, intent, template, roles, applies_to}."
)

# Controlled grounding diagnostic: original and paraphrased instructions share
# the same reference program. They are not included in the guidance requests.
TRANSLATION_CASES = (
    ("momentum", "seed", {"x": "return"},
     "Subtract the twenty-session average of the return series x from its five-session average.",
     "Measure the short-versus-long return trend, using mean x for five days less mean x for twenty days.",
     "sub(ts_mean(x,5),ts_mean(x,20))"),
    ("reversal", "seed", {"x": "return"},
     "Compute the ten-session mean of return x minus the current return x.",
     "Take the amount by which today's x falls below its recent ten-day average.",
     "sub(ts_mean(x,10),x)"),
    ("volatility", "seed", {"x": "return"},
     "Normalize return x by its rolling twenty-session standard deviation.",
     "Divide the present observation of x by its volatility measured over twenty trading days.",
     "div(x,ts_std(x,20))"),
    ("volume", "seed", {"x": "return", "y": "activity"},
     "Compute the rolling Pearson correlation of return x and activity y over twenty sessions.",
     "Measure the twenty-day contemporaneous co-movement of x and y using a correlation coefficient.",
     "ts_corr(x,y,20)"),
    ("intraday", "seed", {"x": "range"},
     "Return the rank of today's intraday range x within its last ten sessions.",
     "Use a ten-day time-series rank of the current range observation x.",
     "ts_rank(x,10)"),
    ("valuation", "seed", {"x": "valuation", "y": "profitability"},
     "Multiply the valuation measure x by profitability measure y.",
     "Form the product of the value indicator x and the profitability indicator y.",
     "mul(x,y)"),
    ("financial_quality", "seed", {"x": "balance", "y": "profitability"},
     "Take the absolute difference between balance indicator x and profitability y.",
     "Measure the unsigned gap separating the balance and earnings-quality signals x and y.",
     "abs(sub(x,y))"),
    ("cashflow", "seed", {"x": "cashflow", "y": "balance"},
     "Divide cash-flow indicator x by the larger of the absolute balance indicator y and 0.5.",
     "Scale x by a denominator given by |y| with a lower bound of one half.",
     "div(x,max(abs(y),0.5))"),
    ("momentum", "edit", {},
     "Replace anchor with its five-session average minus its twenty-session average.",
     "Compare the short and long averages of the existing signal, subtracting the twenty-day average from the five-day average.",
     "sub(ts_mean(anchor,5),ts_mean(anchor,20))"),
    ("reversal", "edit", {},
     "Subtract the current anchor from its ten-session moving average.",
     "Replace the existing signal with the distance below its ten-day mean.",
     "sub(ts_mean(anchor,10),anchor)"),
    ("volatility", "edit", {},
     "Divide anchor by its twenty-session standard deviation floored at 0.5.",
     "Risk-adjust the existing signal using max of its twenty-day rolling standard deviation and one half as denominator.",
     "div(anchor,max(ts_std(anchor,20),0.5))"),
    ("liquidity", "edit", {"x": "activity"},
     "Multiply anchor by the five-session moving average of activity x.",
     "Weight the existing subexpression by mean recent trading activity x over five days.",
     "mul(anchor,ts_mean(x,5))"),
    ("interaction", "edit", {"x": "return"},
     "Calculate the twenty-session rolling Pearson correlation of anchor with return x.",
     "Replace the existing signal by its rolling twenty-day correlation coefficient against x.",
     "ts_corr(anchor,x,20)"),
    ("size", "edit", {"x": "size"},
     "Divide anchor by the greater of absolute size x and 0.5.",
     "Dampen the current expression with a denominator of absolute x, lower bounded by one half.",
     "div(anchor,max(abs(x),0.5))"),
    ("cashflow", "edit", {"x": "cashflow"},
     "Add cash flow x minus its ten-session average to anchor.",
     "Adjust the existing signal by the deviation of current cash-flow x from its ten-day mean.",
     "add(anchor,sub(x,ts_mean(x,10)))"),
    ("intraday", "edit", {},
     "Replace anchor with its ten-session time-series rank minus 0.5.",
     "Center the existing signal's rank among the most recent ten observations at one half.",
     "sub(ts_rank(anchor,10),0.5)"),
)


# Compositional diagnostic with more than one nested operation. The reference
# programs are specified before requests, and the simple suite remains frozen.
CHALLENGE_CASES = (
    ("momentum", "seed", {"x": "return"},
     "Take the five-day mean return x less its twenty-day mean, and divide by the twenty-day standard deviation of x with a floor of 0.5.",
     "Risk-adjust the difference of the short and long mean returns: short is five sessions, long is twenty, and the divisor is max of twenty-session volatility of x and one half.",
     "div(sub(ts_mean(x,5),ts_mean(x,20)),max(ts_std(x,20),0.5))"),
    ("reversal", "seed", {"x": "return", "y": "activity"},
     "Negate the five-session change in x, then multiply it by 0.5 plus the time-series rank of activity y over twenty sessions.",
     "Weight the opposite of the five-day change of return x by the sum of one half and the twenty-day rolling rank of y.",
     "mul(reverse(delta(x,5)),add(0.5,ts_rank(y,20)))"),
    ("interaction", "seed", {"x": "return", "y": "activity"},
     "Subtract the long twenty-day rolling correlation of x and y from their short five-day rolling correlation.",
     "Measure whether recent co-movement is greater than the longer-term co-movement: use a five-session correlation minus a twenty-session correlation.",
     "sub(ts_corr(x,y,5),ts_corr(x,y,20))"),
    ("volume", "seed", {"x": "return", "y": "activity"},
     "Multiply the five-minus-twenty session mean difference of x by the ten-day time-series rank of y minus 0.5.",
     "Form a product of two centered signals: the short less long averages of return x (five and twenty), and y's ten-session rolling rank centered by subtracting one half.",
     "mul(sub(ts_mean(x,5),ts_mean(x,20)),sub(ts_rank(y,10),0.5))"),
    ("financial_quality", "seed", {"x": "balance", "y": "profitability", "z": "valuation"},
     "Take the balance indicator x less profitability y, scale it by the larger of the absolute valuation indicator z and 0.5.",
     "Normalize the signed gap x minus y using a floor of one half on the absolute value of z.",
     "div(sub(x,y),max(abs(z),0.5))"),
    ("valuation", "seed", {"x": "valuation", "y": "profitability"},
     "Divide the twenty-day mean of x by the maximum of the ten-day standard deviation of y and 0.5, then subtract one.",
     "First ratio the long-window value average to a floored short-window profitability dispersion, then center the ratio at one; the windows are twenty and ten sessions.",
     "sub(div(ts_mean(x,20),max(ts_std(y,10),0.5)),1)"),
    ("interaction", "edit", {"x": "activity", "y": "valuation"},
     "Multiply anchor by the ten-day rolling rank of trading activity x minus the twenty-day rolling rank of valuation y.",
     "Use the difference between activity's ten-session rank and valuation's twenty-session rank as a weight on the existing anchor expression.",
     "mul(anchor,sub(ts_rank(x,10),ts_rank(y,20)))"),
    ("volatility", "edit", {},
     "Subtract the ten-day mean from anchor, then divide the deviation by its twenty-day standard deviation floored at 0.5, where the deviation is normalized using anchor's own standard deviation.",
     "Standardize the existing signal relative to its ten-session mean, with max of anchor's twenty-session volatility and one half as the divisor.",
     "div(sub(anchor,ts_mean(anchor,10)),max(ts_std(anchor,20),0.5))"),
    ("cashflow", "edit", {"x": "cashflow", "y": "balance"},
     "Add one half times the difference of cash-flow x and balance y to the five-day average of anchor.",
     "Smooth the current signal over five sessions and add the signed x-minus-y gap multiplied by 0.5.",
     "add(ts_mean(anchor,5),mul(0.5,sub(x,y)))"),
    ("interaction", "edit", {"x": "return", "y": "activity"},
     "Multiply the twenty-day rank of anchor by the negative of the ten-day rolling correlation between x and y.",
     "Use reversed short-horizon co-movement of x and y to weight the existing signal's twenty-session time-series rank. The correlation window is ten sessions.",
     "mul(ts_rank(anchor,20),reverse(ts_corr(x,y,10)))"),
    ("size", "edit", {"x": "size"},
     "Divide anchor by the maximum of 0.5 and the absolute difference between the five-day and twenty-day moving averages of x.",
     "Dampen the existing program using the unsigned short-minus-long average gap of size x (five versus twenty days), with a denominator floor of one half.",
     "div(anchor,max(abs(sub(ts_mean(x,5),ts_mean(x,20))),0.5))"),
    ("liquidity", "edit", {"x": "activity"},
     "Subtract the product of the twenty-day rank of activity x and the twenty-day mean of anchor from the five-day mean of anchor.",
     "Compare short-term smoothed anchor with its activity-weighted long-term average: five-day mean less twenty-day mean times the twenty-day rolling rank of x.",
     "sub(ts_mean(anchor,5),mul(ts_rank(x,20),ts_mean(anchor,20)))"),
)


def cases(challenge=False):
    rows = []
    suite = CHALLENGE_CASES if challenge else TRANSLATION_CASES
    offset = len(TRANSLATION_CASES) if challenge else 0
    for index, (family, kind, roles, first, second, target) in enumerate(suite, offset):
        for wording, text in (("a", first), ("b", second)):
            rows.append(dict(case_id=f"{index+1:02d}{wording}", family=family, kind=kind,
                             slots=roles, intent=text, reference=target))
    return rows


def client_for(model):
    return DeepSeekChatClient(os.environ["DEEPSEEK_API_KEY"], model=model,
                              temperature=.2, timeout_seconds=150)


def request(client, prompt, path, name):
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["prompt"] != prompt:
            raise ValueError(f"Saved request differs in {path.name}")
        return record
    for attempt in range(3):
        try:
            response = client.complete_json(prompt, SYSTEM)
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (IncompleteRead, URLError, TimeoutError):
            if attempt == 2:
                raise
        print(name, "transient request failure, retry", attempt + 1, flush=True)
        sleep(2 ** attempt)
    record = dict(prompt=prompt, system=SYSTEM, model=response.model, request_id=response.raw.get("id"),
                  usage=response.usage, finish_reason=response.finish_reason, result=response.parsed)
    save_json(path, record)
    print(name, response.model, "received", flush=True)
    return record


def generate_family(family, output, model, seeds, edits):
    prompt = (
        f"Develop language-guided plans for the research topic {family}: {FAMILIES[family]}. "
        f"Return exactly {seeds} seed plans and {edits} edit plans, all family='{family}'. "
        "Each seed plan should have a distinct abstract operator structure. Give most seed plans "
        "two different semantic field slots and both short and long window slots where sensible, "
        "so valid fields and windows can be instantiated locally in many ways. Use different "
        "economic mechanisms rather than only changing numeric windows. Edit plans must have "
        "different transformations and contextual applicability. Use at most three named field "
        "slots per plan. Avoid constants or identities that make the signal trivial. "
        "Describe the hypothesis or intended edit in one short sentence. "
        + SCHEMA + ' Return {"guides":[...]} only.'
    )
    raw = request(client_for(model), prompt, output / f"{family}.json", family)
    accepted, rejected = {}, []
    for row in raw["result"]["guides"]:
        try:
            guide = Guide.from_record(row)
            if guide.family != family:
                raise ValueError("Family mismatch")
            accepted.setdefault(guide.id, guide)
        except (ValueError, SyntaxError, KeyError, TypeError, AttributeError) as exc:
            rejected.append(dict(row=row, reason=str(exc)))
    print(family, "valid", len(accepted), "rejected", len(rejected), flush=True)
    return list(accepted.values()), rejected


def collect(output, model, seeds, edits, workers):
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(generate_family, family, output, model, seeds, edits) for family in FAMILIES]
        guides, rejected = {}, []
        for future in futures:
            rows, bad = future.result()
            for guide in rows:
                guides[guide.id] = guide
            rejected.extend(bad)
    save_json(output / "guides.json", dict(model=model, guides=[guide.to_record() for guide in guides.values()],
                                            rejected=rejected, requested_seed_plans=seeds*len(FAMILIES),
                                            requested_edit_plans=edits*len(FAMILIES)))
    print("Collected", len(guides), "distinct structured plans", flush=True)



def repair_edits(output, model, count=4, workers=3):
    """Request missing contextual edits again, keeping the original invalid rows."""
    path = output / "guides.json"
    prior = json.loads(path.read_text(encoding="utf-8"))
    guides = {g.id: g for g in (Guide.from_record(row) for row in prior["guides"])}
    missing = {family: count - sum(g.kind == "edit" and g.family == family for g in guides.values())
               for family in FAMILIES}
    missing = {family: number for family, number in missing.items() if number > 0}

    def repair(item):
        family, number = item
        prompt = (
            f"Translate {number} distinct contextual editing intentions for {family}: {FAMILIES[family]} "
            "into reusable abstract plans. Every output must be kind='edit' and include the literal "
            "identifier anchor inside its template. anchor represents the entire selected input "
            "subexpression, is NOT a field slot, and is NEVER listed in roles. For example "
            "template='sub(anchor,ts_mean(anchor,wl))', roles={}, applies_to=['return']; "
            "or template='mul(anchor,ts_rank(x,ws))', roles={'x':'activity'}, "
            "applies_to=['return','price']. Use these only as format illustrations; write different "
            "transformations specific to the requested economic family. Vary operators and context. "
            "Use x, y, z only for new fields. " + SCHEMA + ' Return {"guides":[...]} only.'
        )
        raw = request(client_for(model), prompt, output / f"repair_{family}.json", f"repair_{family}")
        accepted, rejected = [], []
        for row in raw["result"]["guides"]:
            try:
                guide = Guide.from_record(row)
                if guide.kind != "edit" or guide.family != family:
                    raise ValueError("Kind/family mismatch")
                accepted.append(guide)
            except (ValueError, SyntaxError, KeyError, TypeError, AttributeError) as exc:
                rejected.append(dict(row=row, reason=str(exc)))
        return accepted, rejected

    errors = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(repair, item): item[0] for item in missing.items()}
        for future in as_completed(futures):
            try:
                rows, rejected = future.result()
            except (ValueError, HTTPError, URLError, TimeoutError, IncompleteRead) as error:
                errors[futures[future]] = type(error).__name__
                print("Repair unavailable", futures[future], type(error).__name__, flush=True)
                continue
            for guide in rows:
                guides.setdefault(guide.id, guide)
            prior["rejected"].extend(rejected)
    prior["repair_errors"] = errors
    prior["guides"] = [guides[key].to_record() for key in sorted(guides)]
    prior["repair_requested"] = sum(missing.values())
    save_json(path, prior)
    print("After contextual repair", len(guides), "distinct structured plans", flush=True)

def translate(output, model, challenge=False):
    output.mkdir(parents=True, exist_ok=True)
    inputs = [{key:value for key,value in row.items() if key != "reference"} for row in cases(challenge)]
    prefix="translation_challenge" if challenge else "translation"
    for mode in ("guided", "direct"):
        if mode == "guided":
            prompt = (
                "Translate each instruction literally into a structured plan using the supplied slots. "
                "Use the same case_id, family, kind and natural-language intent. Copy the specified slot "
                "roles, and for edits set applies_to=['any']. Honor exact numeric windows in each request. "
                + SCHEMA + ' Return {"programs":[{case_id,kind,family,intent,template,roles,applies_to},...]}. '
                + json.dumps(inputs, ensure_ascii=False)
            )
        else:
            prompt = (
                "Translate each instruction literally into an executable expression with field variables "
                "x, y, z and anchor as specified per case. Use function-call notation, only these operators: "
                + ", ".join(OPERATORS) + ". Rolling operations accept their stated expressions and final integer window; "
                "ts_corr and ts_covariance take two expressions followed by a window. "
                "Honor the given numeric windows and constants. "
                'Return {"programs":[{"case_id":"...","template":"expression"}]} only. '
                + json.dumps(inputs, ensure_ascii=False)
            )
        request(client_for(model), prompt, output / f"{prefix}_{mode}.json", f"{prefix}_{mode}")
    save_json(output / f"{prefix}_reference.json", cases(challenge))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--edits", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--translation", action="store_true")
    parser.add_argument("--translation-only", action="store_true")
    parser.add_argument("--repair-edits", action="store_true")
    parser.add_argument("--challenge-only", action="store_true")
    args = parser.parse_args()
    if args.repair_edits:
        repair_edits(args.output, args.model, args.edits, args.workers)
    elif not args.translation_only and not args.challenge_only:
        collect(args.output, args.model, args.seeds, args.edits, args.workers)
    if args.translation or args.translation_only or args.challenge_only:
        translate(args.output, args.model, challenge=args.challenge_only)
