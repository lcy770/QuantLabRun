"""Verify that language plans can be re-grounded after the field vocabulary changes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from experiments.dual_ppo.language.language_guidance import GuideCompiler, read_guides
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.runtime.io import save_json
from experiments.dual_ppo.language_guidance_study import OUTPUT, POOLS


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def surviving(rows, grammar):
    valid = 0
    for row in rows:
        try:
            grammar.validate(Node.from_dict(row["ast"]))
            valid += 1
        except (ValueError, KeyError):
            pass
    return valid


def run(root, guides, output):
    archives, grammars = {}, {}
    for pool in POOLS:
        home = root/pool
        archives[pool] = [json.loads(line) for line in (home/"language_seeds.jsonl").read_text(encoding="utf-8").splitlines()]
        grammars[pool] = read(home/"archive_report.json")["grammar"]
    result = {}
    for pool in POOLS:
        other = "csi500" if pool == "csi300" else "csi300"
        current, target = grammars[pool], grammars[other]
        result[pool] = dict(cross_pool=dict(target=other,
                    fixed_formula_valid=surviving(archives[pool],Grammar(**target)),
                    regrounded_size=len(archives[other]),regrounded_families=dict(Counter(r["family"] for r in archives[other]))))
        # Remove exactly 20% of field names reproducibly, with no labels. The
        # fixed formula arm may only use its surviving formulas; the plan arm
        # can bind the same intents to available fields.
        rng=Random(1207)
        fields=current["fields"]
        removed=set(rng.sample(fields,len(fields)//5))
        reduced=Grammar(**{**current,"fields":[field for field in fields if field not in removed]})
        compiler=GuideCompiler(reduced,guides)
        regrounded,deficits=compiler.archive()
        result[pool]["schema_stress"]=dict(removed=sorted(removed),original_fields=len(fields),
            remaining_fields=len(reduced.fields),fixed_formula_valid=surviving(archives[pool],reduced),
            regrounded_size=len(regrounded),quotas=dict(Counter(row["family"] for row in regrounded)),
            deficits=deficits)
    save_json(output,result)
    for pool,row in result.items():
        print(pool,row,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=OUTPUT/"refined")
    p.add_argument("--guides",type=Path,default=OUTPUT/"raw/guides.json")
    p.add_argument("--output",type=Path,default=OUTPUT/"schema_transfer.json")
    args=p.parse_args()
    run(args.root,read_guides(args.guides),args.output)
