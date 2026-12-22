"""Build a balanced, signal-deduplicated QuantLab initial library."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from generate import CATEGORIES, CONFIG, EXTENDED_CATEGORIES, OUTPUT, ROOT, save
sys.path.insert(0,str(ROOT))
from single_factor.hierarchical.expressions.ast import Grammar, Node, walk
from single_factor.hierarchical.runtime.io import digest

POOLS = ("csi300","csi500")
METRICS=("ic","rank_ic","icir","coverage")
BASIC_FAMILIES = {"gap":"intraday","downside":"volatility","value_traded":"volume",
                  "relative_strength":"momentum","dependence":"interactions"}
FAMILY_FIELDS = {
    "valuation":{"earnings_yield","book_to_price","sales_to_price","cashflow_to_price","dividend_yield"},
    "profitability":{"return_on_assets","operating_margin","gross_margin","asset_turnover"},
    "financial_quality":{"cash_to_assets","liabilities_to_assets","current_ratio"},
    "cashflow":{"operating_cash_to_assets","capex_to_assets","cashflow_to_price","free_cashflow_to_assets"},
    "capitalization":{"log_mcap","log_floatcap","free_float_ratio"},
    "liquidity":{"TurnoverRate"},
    "volume":{"volume","amount"},
}


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def quality(record,thresholds):
    score = [min(record["validation"][p][k]/value for p in POOLS) for k,value in zip(METRICS,thresholds)]
    return sum(np.clip(score[:3],0,5))/3


def economic_family(family,fields):
    fields = {f.removeprefix("pct_") for f in fields}
    if family not in FAMILY_FIELDS or FAMILY_FIELDS[family].intersection(fields):
        return family
    hits = [group for group,feature in FAMILY_FIELDS.items() if feature.intersection(fields)]
    return hits[0] if len(hits)==1 else "interactions" if hits else "intraday"


def write_lines(path, data):
    stage = path.with_suffix(".tmp")
    with stage.open("w",encoding="utf8") as f:
        for r in data:
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    stage.replace(path)


def select(target, similarity, topology_limit, include_basic, equal_categories=False):
    config=json.loads(CONFIG.read_bytes())
    screening=json.loads((OUTPUT/"screening.json").read_bytes())
    panel=json.loads((OUTPUT/"panel_manifest.json").read_bytes())
    grammar=Grammar(**config["grammar"])
    families = list(EXTENDED_CATEGORIES if include_basic else CATEGORIES)
    quota = {k:target//len(families)+(i<target%len(families)) for i,k in enumerate(families)}
    thresholds=np.array(config["reward"]["thresholds"])
    previous=Path(config["initial_library"])
    previous_ids = {grammar.validate(Node.from_dict(r["ast"])).id for r in records(previous)} if previous.exists() else set()
    sources = [OUTPUT,OUTPUT.parent] if include_basic else [OUTPUT]
    entries = {}
    raw_passes = Counter()
    flow = Counter()
    for folder in sources:
        for record in records(folder/"validation.jsonl"):
            flow["evaluated"]+=1
            if not record["validated"]:
                continue
            tree = grammar.validate(Node.from_dict(record["ast"]))
            fields = {n.symbol for _,n in walk(tree) if n.symbol in grammar.fields}
            family = BASIC_FAMILIES.get(record["family"],record["family"]) if include_basic else record["family"]
            family = economic_family(family,fields) if include_basic else family
            raw_passes[family]+=1
            assert tree.id==record["id"]
            assert all((np.array([record["validation"][p][k] for k in METRICS])>=thresholds).all() for p in POOLS)
            if tree.id in previous_ids or tree.id in entries:
                flow["canonical_duplicate_or_prior_library"]+=1
                continue
            vector = folder/"signal_fingerprints"/f"{tree.id}.npy"
            if not vector.exists():
                raise FileNotFoundError(vector)
            record["family"]=family
            record["provenance"]["response_path"] = str((folder/"responses"/record["provenance"]["batch"]).relative_to(ROOT))
            record["field_set"] = sorted(fields)
            record["quality"]=float(quality(record,thresholds))
            entries[tree.id]=(record,vector)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    items=sorted(entries.values(),key=lambda x:(-x[0]["quality"],x[0]["id"]))
    if not items:
        raise ValueError("No qualified formula to diversify")
    raw_vectors=np.stack([np.load(v) for _,v in items])
    vectors=torch.as_tensor(raw_vectors,device=device,dtype=torch.float32)
    vectors=torch.nn.functional.normalize(vectors,dim=1)
    trees,usage,groups,hashes=Counter(),Counter(),defaultdict(deque),set()
    for ix,(r,_) in enumerate(items):
        groups[r["family"]].append(ix)
    selected=[]
    chosen_ids=torch.empty(min(target,len(items)),dtype=torch.int64,device=device)
    with torch.inference_mode():
        while len(selected)<target:
            available=sorted((n for n in groups if groups[n] and (not equal_categories or usage[n]<quota[n])),
                             key=lambda n:(usage[n],len(groups[n]),families.index(n)))
            if not available:
                break
            for family in available:
                while groups[family]:
                    ix=groups[family].popleft()
                    record=items[ix][0]
                    if trees[record["topology"]]>=topology_limit:
                        flow["topology_limit"]+=1
                        continue
                    pair=tuple(record["signal_hashes"])
                    if pair in hashes:
                        flow["same_quantized_normalized_signal"]+=1
                        continue
                    closest=(vectors.index_select(0,chosen_ids[:len(selected)])@vectors[ix]).abs().max().item() if selected else 0.
                    if closest>=similarity:
                        flow["near_duplicate_signal"]+=1
                        continue
                    chosen_ids[len(selected)]=ix
                    selected.append({**record,"closest_preceding_signal_similarity":float(closest)})
                    trees[record["topology"]]+=1
                    hashes.add(pair)
                    usage[family]+=1
                    break
                if len(selected)==target:
                    break
    balanced={p:{k:min((v["validation"][p][k] for v in selected),default=None) for k in METRICS} for p in POOLS}
    filename="library.jsonl" if len(selected)==target else "qualified_library.jsonl"
    write_lines(OUTPUT/filename,selected)
    n_files=sum(len(list((folder/"responses").glob("batch_*.json"))) for folder in sources)
    named={name:usage[name] for name in families}
    assert len(set(v["id"] for v in selected))==len(selected)
    assert len(hashes)==len(selected)
    manifest={"target":target,"library_size":len(selected),"complete":len(selected)==target,
             "library_file":filename,"library_hash":digest(selected),"deepseek_response_batches":n_files,
             "latest_screening_label":screening["dates"]["latest_screening_label"],
             "screening":screening["dates"],"gates":screening["thresholds"],"grammar":config["grammar"],
             "categories":named,"category_targets":quota,"equal_category_quota_enforced":equal_categories,
             "qualified_before_diversification":dict(raw_passes),
             "filters":dict(flow),"distinct_operator_topologies":len(trees),
             "max_same_topology":max(trees.values(),default=0),"topology_limit":topology_limit,
             "sampled_signal_similarity_limit":similarity,"passed_metric_minimum":balanced,
             "fit_direction":"equal-weight 2024 daily mean IC across two pools, matured before 2025",
             "label":"20-session compound close/previous-close reference returns",
             "data_sha256":panel["inputs_sha256"]}
    save(OUTPUT/"library_manifest.json",manifest)
    with (OUTPUT/"accepted_metrics.csv").open("w",encoding="utf-8-sig",newline="") as file:
        columns=["id","family","expression","direction","topology","scope","period",*METRICS]
        w=csv.DictWriter(file,fieldnames=columns)
        w.writeheader()
        for r in selected:
            meta={n:r[n] for n in columns[:5]}
            for p in POOLS:
                v=r["validation"][p]
                w.writerow({**meta,"scope":p,"period":"2025-2026",**{k:v[k] for k in METRICS}})
                for year,yearly in v["years"].items():
                    w.writerow({**meta,"scope":p,"period":year,**{k:yearly[k] for k in METRICS}})
    print("Library",len(selected),"/",target,"topologies",len(trees),"families",named,"filters",dict(flow),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target",type=int,default=3000)
    cli.add_argument("--similarity",type=float,default=.98)
    cli.add_argument("--topology-limit",type=int,default=16)
    cli.add_argument("--include-basic",action="store_true")
    cli.add_argument("--equal-categories",action="store_true")
    a=cli.parse_args()
    select(a.target,a.similarity,a.topology_limit,a.include_basic,a.equal_categories)
