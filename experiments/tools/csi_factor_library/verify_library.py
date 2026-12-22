"""Rebuild representative metrics on CPU and verify every formula's DeepSeek provenance."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from generate import CONFIG, OUTPUT, ROOT, save
from screen import ANCHOR, DATA, FIT_START, SCREEN_START, WINDOW
from select_library import METRICS, POOLS, records
sys.path.insert(0,str(ROOT))
from single_factor.data import PanelData
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.runtime.io import digest
from single_factor.hierarchical.selection.evaluation import daily_correlation
from single_factor._vendor.alphagen.utils.correlation import batch_spearmanr


def verify():
    torch.set_num_threads(3)
    config=json.loads(CONFIG.read_bytes())
    manifest=json.loads((OUTPUT/"library_manifest.json").read_bytes())
    entries=list(records(OUTPUT/manifest["library_file"]))
    grammar=Grammar(**config["grammar"])
    assert len(entries)==manifest["library_size"] and digest(entries)==manifest["library_hash"]
    assert len({row["id"] for row in entries})==len(entries)
    assert len({tuple(row["signal_hashes"]) for row in entries})==len(entries)
    assert Counter(row["family"] for row in entries)==+Counter(manifest["categories"])
    limits=manifest["gates"]
    representatives = {}
    response_cache={}
    for row in entries:
        p=row["provenance"]
        src=ROOT/p["response_path"]
        if src not in response_cache:
            response_cache[src]=json.loads(src.read_bytes())
        response=response_cache[src]
        raw=response["factors"][p["index"]]
        expression=raw if isinstance(raw,str) else raw["expression"]
        parameters=p.get("substituted_windows",{})
        text=WINDOW.sub(lambda m:str(parameters[m.group()]),expression)
        if p.get("substituted_anchor") is not None:
            assert p["substituted_anchor"] in response["anchor_expansions"]
            text=ANCHOR.sub(lambda m:p["substituted_anchor"],text)
        assert response["model"]==p["model"]
        assert grammar.parse(text).id==grammar.validate(Node.from_dict(row["ast"])).id==row["id"]
        assert all(row["validation"][pool][metric]>=limits[metric] for pool in POOLS for metric in METRICS)
        assert row["closest_preceding_signal_similarity"] < manifest["sampled_signal_similarity_limit"]
        representatives.setdefault(row["family"],row)

    data=np.load(DATA)
    h=config["target_horizon"]
    back=config["lookback"]
    panel=PanelData({f:data[f] for f in grammar.fields},data["dates"],data["identities"],back,h)
    dates=pd.DatetimeIndex(data["dates"])
    signal_days=dates[back:len(dates)-h]
    maturity=dates[back+h:]
    fit=(signal_days>=FIT_START)&(maturity<SCREEN_START)
    eligible=signal_days>=SCREEN_START
    y=data["target"][back:len(dates)-h]
    results={}
    for family,row in representatives.items():
        factor=grammar.compile(Node.from_dict(row["ast"])).evaluate(panel).detach().numpy().astype(float)
        fit_means=[]
        comparisons={}
        for pool in POOLS:
            membership=data[pool][back:len(dates)-h]
            fit_history=daily_correlation(factor[fit],y[fit],membership[fit])
            fit_means.append(np.nanmean(fit_history))
            raw,target,mask=factor[eligible],y[eligible],membership[eligible]
            valid=mask & np.isfinite(raw) & np.isfinite(target)
            daily=daily_correlation(raw,target,mask)
            ranks=batch_spearmanr(torch.from_numpy(np.where(valid,raw,np.nan)),
                                   torch.from_numpy(np.where(valid,target,np.nan))).numpy()
            ranks[~np.isfinite(daily)]=np.nan
            ic=np.nanmean(daily)*row["direction"]
            comparison={"ic":float(ic),"rank_ic":float(np.nanmean(ranks)*row["direction"]),
                        "icir":float(ic/np.nanstd(daily)),
                        "coverage":float(valid.sum()/(mask & np.isfinite(target)).sum())}
            error={metric:abs(comparison[metric]-row["validation"][pool][metric]) for metric in METRICS}
            assert all(v<=0.002 for v in error.values()), (family,pool,error)
            assert all(comparison[metric]>=limits[metric] for metric in METRICS), (family,pool,comparison)
            comparisons[pool]={"metrics":comparison,"absolute_difference":error}
        assert (1 if np.mean(fit_means)>=0 else -1)==row["direction"]
        results[family]={"id":row["id"],"comparison":comparisons}
    save(OUTPUT/"verification.json",{"records_checked":len(entries),"cpu_recalculated":len(results),
                                    "metrics_match_tolerance":0.002,"checks":results,"passed":True})
    print("Verified provenance for",len(entries),"records, independently recalculated",len(results),"families",flush=True)


if __name__=="__main__":
    verify()
