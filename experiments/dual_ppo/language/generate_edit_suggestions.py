"""Request reusable, typed DeepSeek rewrite suggestions without sending stock observations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from random import Random
import sys

from experiments.dual_ppo.history_run import ROOT
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import study_inputs
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.runtime.io import run_lock, save_json

sys.path.insert(0, str(ROOT / "backend"))
from custom_bt.ai_research.llm_client import DeepSeekChatClient


OUTPUT = ROOT / "var/experiments/market_dual_csi_llm_edits_20261218"


def generate(pool, batches, model):
    config, _, _, bank, _, _, _ = study_inputs(pool)
    grammar = Grammar(**{**config["grammar"], "max_nodes":24})
    home = OUTPUT / pool
    with run_lock(home):
        client = DeepSeekChatClient(os.environ["DEEPSEEK_API_KEY"], model=model, temperature=.75, timeout_seconds=95)
        ordered = sorted(bank, key=lambda tree: (tree.node_count, tree.id))
        rng = Random(20261218)
        strata = [ordered[:1000], ordered[1000:2000], ordered[2000:]]
        jobs = [(i, [tree for group in strata for tree in rng.sample(group, 2)]) for i in range(batches)]

        def request(job):
            i, sources = job
            path = home / f"batch_{i:03d}.json"
            if path.is_file():
                return read_json(path)
            prompt = (
                "For each source factor propose six materially distinct edits to the formula. "
                "Include replacements of a field by a valid subexpression, whole-subtree substitutions, "
                "multi-horizon contrasts, risk normalization, and interactions with another economic input "
                "where meaningful. Vary the mechanism instead of just swapping constants. "
                "The Actor will later choose one proposal. Do not estimate performance or use future data. "
                "Use only this typed functional grammar. " + json.dumps(grammar.config()) + "\n"
                "Indexed source formulas: " + json.dumps([tree.text() for tree in sources]) + "\n"
                'Return JSON {"edits":[{"source_index":0,"expression":"valid complete edited factor",'
                '"method":"short economic rationale"}]}. Indexes are zero based. '
                "Preserve dimensions where required, use valid windows, avoid constant signals and duplicate formulas."
            )
            response = client.complete_json(prompt, "You propose legitimate, diverse quantitative factor edits in a restricted DSL.")
            edits = response.parsed.get("edits") if isinstance(response.parsed,dict) else None
            if not isinstance(edits,list):
                raise ValueError("Missing list of edits in model response")
            rows = {}
            for item in edits:
                try:
                    tree = grammar.parse(item["expression"])
                    source_index = int(item["source_index"])
                    if not 0 <= source_index < len(sources) or tree.id == sources[source_index].id:
                        continue
                except (ValueError, SyntaxError, KeyError, TypeError, IndexError):
                    continue
                rows.setdefault(tree.id, dict(ast=tree.to_dict(), source_index=source_index,
                                             source=sources[source_index].text(), method=str(item.get("method",""))))
            item = dict(batch=i, prompt=prompt, model=response.model, request_id=response.raw.get("id"),
                        usage=response.usage, returned=len(edits), valid=list(rows.values()))
            save_json(path,item)
            return item

        records = {}
        with ThreadPoolExecutor(max_workers=min(4,batches)) as executor:
            for result in executor.map(request,jobs):
                for row in result["valid"]:
                    from single_factor.hierarchical.expressions.ast import Node
                    records.setdefault(Node.from_dict(row["ast"]).id, row)
                print(pool, "DeepSeek edit batch", result["batch"], "valid", len(result["valid"]), flush=True)
        save_json(home / "proposals.json", list(records.values()))
        print(pool, "distinct validated targeted edits",len(records),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--model", default="deepseek-flash")
    args=parser.parse_args()
    if args.batches < 1:
        parser.error("batches must be positive")
    generate(args.pool,args.batches,args.model)
