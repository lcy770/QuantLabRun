"""Screen DeepSeek formulas with the frozen CSI membership, using QuantLab operators."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
from itertools import product
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from generate import CONFIG, EXTENDED_FIELDS, OUTPUT, ROOT, save
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiments/tools/csi_history"))
from assemble import (attach_by_date, attach_float, attach_financial, equity_quotes,
                      financial_events, FINANCIAL_FIELDS, float_history, panel_quotes, path_for, STORE)
from single_factor.data import PanelData
from single_factor.hierarchical.expressions.ast import Grammar, walk
from single_factor.prepare_budget_study import forward_labels, missing_turnover, reference_panel

POOLS = ("csi300","csi500")
FIT_START = "2024-01-01"
SCREEN_START = "2025-01-01"
CUTOFF = "2026-11-25"
METRICS = ("ic","rank_ic","icir","coverage")
DATA = OUTPUT/"panel.npz"
BASE_FIELDS = ["open","close","high","low","volume","amount","TurnoverRate"]


def input_hash(file):
    with file.open("rb") as data:
        return hashlib.file_digest(data,"sha256").hexdigest()


def ratio(numerator,denominator,positive=False):
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator>0 if positive else denominator!=0)
    return np.divide(numerator,denominator,out=np.full_like(denominator,np.nan,dtype=float),where=valid)


def extra_values(frame,mapping):
    company = mapping[["security_id","company_id"]].drop_duplicates()
    assert company.security_id.is_unique
    panel = frame[["trade_date","security_id","close","open","high","low","prev_close"]].merge(
        company,on="security_id",validate="many_to_one")
    by_year = []
    for year,group in panel.groupby(panel.trade_date.dt.year):
        for name in ("valuation","valuation_legacy"):
            group = attach_by_date(group,name,year)
        by_year.append(group.reset_index(drop=True))
    panel = pd.concat(by_year,ignore_index=True)
    panel = attach_float(panel,float_history())
    for name in ("income","balance","cashflow"):
        columns=FINANCIAL_FIELDS[name]
        if name=="balance":
            columns += ("TotalCurrentAssets","TotalCurrentLiability")
        events=financial_events(name,columns)
        panel=attach_financial(panel,events,name)
        if name=="balance":
            from assemble import asof_values
            extra=asof_values(panel,events,"company_id","available_after",list(columns[-2:]))
            for key in columns[-2:]:
                panel["balance_"+key]=extra[key]
    def get(name):
        return pd.to_numeric(panel[name],errors="coerce").to_numpy(dtype=float)
    assets,rev = get("balance_TotalAssets"),get("income_OperatingRevenue")
    price,ref = get("close"),get("prev_close")
    high,low,open_ = get("high"),get("low"),get("open")
    const=np.ones(len(panel))
    caps,floats = get("total_mv_raw"),get("float_mv_raw")
    f = {
        "daily_return":ratio(price, ref,True)-1, "gap_return":ratio(open_,ref,True)-1,
        "relative_range":ratio(high-low,ref,True), "close_location":ratio(price-low,high-low,True),
        "earnings_yield":ratio(const,get("pe")), "book_to_price":ratio(const,get("pb")),
        "sales_to_price":ratio(const,get("ps")), "cashflow_to_price":ratio(const,get("pcf")),
        "dividend_yield":get("dividend_yield_raw")/100,
        "return_on_assets":ratio(get("income_NPParentCompanyOwners"),assets,True),
        "operating_margin":ratio(get("income_OperatingProfit"),rev,True),
        "gross_margin":ratio(rev-get("income_OperatingCost"),rev,True), "asset_turnover":ratio(rev,assets,True),
        "cash_to_assets":ratio(get("balance_CashEquivalents"),assets,True),
        "liabilities_to_assets":ratio(get("balance_TotalLiability"),assets,True),
        "current_ratio":ratio(get("balance_TotalCurrentAssets"),get("balance_TotalCurrentLiability"),True),
        "operating_cash_to_assets":ratio(get("cashflow_NetOperateCashFlow"),assets,True),
        "capex_to_assets":ratio(get("cashflow_FixIntanOtherAssetAcquiCash"),assets,True),
        "log_mcap":np.log(np.where(caps>0,caps,np.nan)), "log_floatcap":np.log(np.where(floats>0,floats,np.nan)),
        "free_float_ratio":ratio(get("free_float_shares")*price,caps,True),
    }
    assert set(f)==set(EXTENDED_FIELDS)
    return pd.concat([panel[["trade_date","security_id"]],pd.DataFrame(f)],axis=1)


def inputs(config):
    grammar = config["grammar"]
    fields = grammar["fields"]
    files = {}
    membership = {}
    for pool in POOLS:
        pool_files = [ROOT/"var"/pool/"membership"/f"{year}.parquet" for year in range(2024,2027)]
        for file in pool_files:
            files[str(file.relative_to(ROOT))] = input_hash(file)
        membership[pool] = pd.concat([pd.read_parquet(p,columns=["trade_date","security_id","code","company_id"])
                                      for p in pool_files],ignore_index=True)
    combined = pd.concat(membership.values(),ignore_index=True).drop_duplicates()
    identities = np.sort(combined.security_id.unique().astype("int64"))
    mapping = combined[["code","security_id"]].drop_duplicates()
    if mapping.code.duplicated().any():
        raise ValueError("Ambiguous six-digit code across this panel's membership history")
    calendar_path = STORE/"calendar_daily.parquet"
    files[str(calendar_path.relative_to(ROOT))] = input_hash(calendar_path)
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(calendar_path).trade_date)).sort_values()
    lookback = grammar["max_lookback"]
    first = dates.searchsorted(FIT_START)-lookback
    dates = dates[first:dates.searchsorted(CUTOFF,side="right")]
    assembled = []
    for year in range(dates[0].year,2027):
        for label in ("dws","quote","cdr"):
            file = STORE/"shards"/label/f"{year}.parquet"
            files[str(file.relative_to(ROOT))] = input_hash(file)
        dws,_ = panel_quotes(year)
        dws = dws.merge(mapping,on="code",validate="many_to_one")
        dws = dws[dws.close.gt(0)].set_index(["trade_date","security_id"])
        quote = equity_quotes(year).set_index(["trade_date","security_id"])
        cdr = equity_quotes(year,"cdr").set_index(["trade_date","security_id"])
        quote = cdr.combine_first(quote)
        names = BASE_FIELDS+["prev_close"]
        merged = quote.reindex(columns=names).loc[lambda x:x.index.get_level_values("security_id").isin(identities)]
        primary = dws.reindex(columns=names)
        merged = primary.combine_first(merged)
        assembled.append(merged.reset_index())
    frame = pd.concat(assembled,ignore_index=True)
    frame = frame[frame.trade_date.isin(dates)].copy()
    def matrix(name,src=frame):
        return src.pivot(index="trade_date",columns="security_id",values=name).reindex(
            index=dates,columns=identities).to_numpy(dtype=np.float64)
    raw = {name:matrix(name) for name in BASE_FIELDS}
    raw["TurnoverRate"], _ = missing_turnover(raw["TurnoverRate"],raw["volume"])
    adjusted, returns, _ = reference_panel(raw,matrix("prev_close"))
    extras = [f for f in fields if f in EXTENDED_FIELDS]
    if extras:
        supplement = extra_values(frame,combined)
        adjusted.update({name:matrix(name,supplement) for name in extras})
        for name in ("valuation","valuation_legacy","income","balance","cashflow","free_float"):
            file = path_for(name)
            if not file.exists():
                file = path_for(name,"focused")
            files[str(file.relative_to(ROOT))] = input_hash(file)
        for year in range(2023,2027):
            file = path_for("valuation_legacy",year)
            if file.exists():
                files[str(file.relative_to(ROOT))] = input_hash(file)
    horizon = int(config["target_horizon"])
    labels = forward_labels(returns,horizon)
    data = {**{k:v.astype("float32") for k,v in adjusted.items()},
            "dates":dates.to_numpy(),"identities":identities,"target":labels}
    for name, rows in membership.items():
        mask = np.zeros(labels.shape,dtype=bool)
        a,b = dates.get_indexer(pd.to_datetime(rows.trade_date)),np.searchsorted(identities,rows.security_id)
        if (a < 0).any() or not np.array_equal(identities[b],rows.security_id):
            raise ValueError("Missing membership identity or calendar session")
        mask[a,b] = True
        expected = int(name[-3:])
        assert (mask[dates>=FIT_START].sum(axis=1)==expected).all()
        data[name] = mask
    if any(name.startswith("pct_") for name in fields):
        from add_percentiles import percentile_fields
        percentile_fields(data)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    temp = DATA.with_name("panel.building.npz")
    np.savez_compressed(temp,**data)
    temp.replace(DATA)
    coverage = {p:{k:float((np.isfinite(data[k])&data[p]).sum()/data[p].sum()) for k in fields} for p in POOLS}
    manifest = {"inputs_sha256":files,"rows":len(dates),"securities":len(identities),"feature_coverage":coverage,
                "warmup_first":str(dates[0].date()),"fit_start":FIT_START,
                "screen_start":SCREEN_START,"label_cutoff":CUTOFF,
                "horizon":horizon,"screening_last_signal":str(dates[-horizon-1].date())}
    save(OUTPUT/"panel_manifest.json",manifest)
    print("Panel",manifest["rows"],manifest["securities"],manifest["screening_last_signal"],flush=True)


class CachedPanel(PanelData):
    def __init__(self,arrays,dates,identities,lookback,future,device):
        super().__init__(arrays,dates,identities,lookback,future)
        self.feature_tensors = {name:torch.from_numpy(data).to(device) for name,data in arrays.items()}
        self.data = self.data.to(device)

    def feature(self,name,period=slice(0,1)):
        lower = period.start + self.max_backtrack_days
        upper = period.stop + self.max_backtrack_days + self.n_days - 1
        return self.feature_tensors[name][lower:upper]


def standardize(x, mask):
    count = mask.sum(dim=1).clamp_min(1)
    safe = torch.where(mask,x,0)
    scale = safe.abs().amax(dim=1).clamp_min(torch.finfo(x.dtype).tiny)
    scaled = safe/scale[:,None]
    centered = torch.where(mask,scaled - (scaled.sum(1)/count)[:,None],0)
    rms = ((centered * centered).sum(1)/count).sqrt()
    active = (count >= 3) & (rms>1e-12)
    return centered / torch.where(active,rms,1)[:,None], active, count


def correlation(x,y,mask):
    z,active,n = standardize(x,mask)
    label,has_label,_ = standardize(y,mask)
    values = (z*label).sum(1)/n
    return values.clamp(-1,1).masked_fill(~(active & has_label),torch.nan)


def rank_rows(x,mask):
    ordered,index = torch.sort(x.masked_fill(~mask,torch.inf),dim=1)
    different = ordered[:,1:] != ordered[:,:-1]
    slots = torch.arange(x.shape[1],device=x.device,dtype=x.dtype).expand_as(x)
    left = torch.cat((slots[:,:1],torch.where(different,slots[:,1:],0)),dim=1).cummax(1).values
    final = x.shape[1]-1
    right = torch.cat((torch.where(different,slots[:,:-1],final),slots[:,-1:]),dim=1).flip(1).cummin(1).values.flip(1)
    return torch.empty_like(x).scatter_(1,index,(left+right)/2).masked_fill(~mask,0)


def daily_summary(values):
    finite = torch.isfinite(values)
    clean = torch.where(finite,values,0)
    count = finite.sum().clamp_min(1)
    average = clean.sum()/count
    deviation = (torch.where(finite,(values-average)**2,0).sum()/count).sqrt()
    return average, deviation, finite.sum()


class PoolSlice:
    def __init__(self, rows, members, labels, device):
        i,j = np.nonzero(members[rows])
        width = members[rows[0]].sum()
        self.dates = torch.as_tensor(rows,device=device)
        self.stocks = torch.as_tensor(j.reshape(len(rows),width),device=device)
        self.y = torch.as_tensor(labels[rows[i],j].reshape(len(rows),width),device=device,dtype=torch.float32)
        self.valid = torch.isfinite(self.y)
        self.eligible = self.valid.sum().clamp_min(1)
        self.label_ranks = rank_rows(self.y,self.valid)

    def take(self, x):
        return x[self.dates[:,None],self.stocks]

    def pearson(self, x):
        values = self.take(x)
        mask = self.valid & values.isfinite()
        daily = correlation(values,self.y,mask)
        mean,deviation,days = daily_summary(daily)
        return values, mask, daily, torch.stack([mean, mean/deviation, mask.sum()/self.eligible, days])

    def spearman(self, values,mask):
        targets = self.label_ranks if torch.equal(mask,self.valid) else rank_rows(self.y,mask)
        return correlation(rank_rows(values,mask),targets,mask)


def topology(tree):
    node = tree
    while node.symbol in {"reverse","abs","log","sign"}:
        node = node.children[0]
    def structure(n):
        if n.symbol in ("window","constant"):
            return n.symbol
        if not n.children:
            return "field"
        children = [structure(c) for c in n.children]
        if n.symbol in {"add","mul","max","min"}:
            children.sort()
        return n.symbol+"("+",".join(children)+")"
    return structure(node)


WINDOW = re.compile(r"\bw[123]\b")
ANCHOR = re.compile(r"\banchor\b")


def variants(text,windows,anchors=()):
    tokens = sorted(set(WINDOW.findall(text)))
    stable_refs=anchors if ANCHOR.search(text) else [None]
    choices = list(product(product([v for v in windows if v>1],repeat=len(tokens)),stable_refs))
    if len(choices)>24:
        choices = sorted(choices,key=lambda value:hashlib.sha256(
            (text+repr(value) if ANCHOR.search(text) else repr(value[0])).encode()).digest())[:24]
    for values,anchor in choices:
        parameters = dict(zip(tokens,values))
        changed = WINDOW.sub(lambda m:str(parameters[m.group()]),text)
        if anchor is not None:
            changed = ANCHOR.sub(lambda m:anchor,changed)
        yield changed,parameters,anchor


def candidates(grammar):
    result = {}
    rejected = Counter()
    templates_seen=set()
    for src in sorted((OUTPUT/"responses").glob("batch_*.json")):
        batch = json.loads(src.read_bytes())
        for i,item in enumerate(batch["factors"]):
            try:
                expression = item if isinstance(item,str) else item["expression"]
                compact="".join(expression.split())
                if compact in templates_seen:
                    rejected["repeated_response_formula"] += 1
                    continue
                templates_seen.add(compact)
                for text,params,anchor in variants(compact,grammar.windows,batch.get("anchor_expansions",())):
                    try:
                        candidate = grammar.parse(text)
                        if any(grammar.windowed.get(n.symbol) and any(not any(s.symbol in grammar.fields for _,s in walk(v))
                            for v in n.children[:-1]) for _,n in walk(candidate)):
                            raise ValueError("constant window operand")
                        if candidate.id not in result:
                            result[candidate.id] = (candidate,batch["category"],src.name,i,batch["model"],params,anchor)
                        else:
                            rejected["canonical_duplicate"] += 1
                    except (ValueError,KeyError,SyntaxError,TypeError):
                        rejected["invalid_dsl"] += 1
            except (TypeError,ValueError,KeyError,SyntaxError,AttributeError):
                rejected["invalid_dsl"] += 1
    return result,rejected


def scalar(value):
    v = float(value)
    return v if math.isfinite(v) else None


def score(config,device,limit,prefer_anchors=False,min_batch=0,balanced=False):
    torch.set_num_threads(3)
    grammar = Grammar(**config["grammar"])
    if not DATA.exists():
        inputs(config)
    data = dict(np.load(DATA))
    dates = pd.DatetimeIndex(data["dates"])
    back, horizon = config["lookback"],config["target_horizon"]
    panel = CachedPanel({k:data[k] for k in grammar.fields},dates,data["identities"],back,horizon,device)
    eval_dates = dates[back:len(dates)-horizon]
    labels = data["target"][back:len(dates)-horizon]
    members = {p:data[p][back:len(dates)-horizon] for p in POOLS}
    maturity = dates[back+horizon:]
    fit = np.flatnonzero((eval_dates>=FIT_START)&(maturity<SCREEN_START))
    screening = np.flatnonzero(eval_dates>=SCREEN_START)
    assert len(fit)>100 and len(screening)>400 and maturity[fit[-1]]<eval_dates[screening[0]]
    fit_sets = {p:PoolSlice(fit,members[p],labels,device) for p in POOLS}
    screen_sets = {p:PoolSlice(screening,members[p],labels,device) for p in POOLS}
    samples = [np.linspace(0,len(screening)-1,28,dtype=int), np.linspace(0,len(fit)-1,12,dtype=int)]
    thresholds = np.array(config["reward"]["thresholds"])
    path = OUTPUT/"validation.jsonl"
    completed = {r["id"]:r for r in (json.loads(s) for s in path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}
    batch, rejected = candidates(grammar)
    pending = sorted((r for k,r in batch.items() if k not in completed and int(r[2][6:10])>=min_batch),
                     key=lambda r:(prefer_anchors and r[6] is None,r[2],r[3]))
    if balanced:
        queues=defaultdict(deque)
        for row in pending:
            queues[row[1]].append(row)
        pending=[]
        while any(queues.values()):
            pending.extend(q.popleft() for q in queues.values() if q)
    if limit:
        pending=pending[:limit]
    accepted = sum(r["validated"] for r in completed.values())
    dataset = {"fit_days":len(fit),"screen_days":len(screening),"fit_last_label":str(maturity[fit[-1]].date()),
               "screen_first":str(eval_dates[screening[0]].date()),"screen_last":str(eval_dates[screening[-1]].date()),
               "latest_screening_label":str(maturity[screening[-1]].date())}
    save(OUTPUT/"screening.json",{"grammar":config["grammar"],"thresholds":dict(zip(METRICS,thresholds.tolist())),
         "dates":dataset,"unique_valid_dsl":len(batch),"rejected_at_parse":dict(rejected)})
    fingerprints=OUTPUT/"signal_fingerprints"
    fingerprints.mkdir(exist_ok=True)
    print("Screen",device,"existing",len(completed),"pending",len(pending),"accepted",accepted,flush=True)
    with torch.inference_mode(), path.open("a",encoding="utf-8") as out:
        for number,(tree,category,batch_file,index,model,params,anchor) in enumerate(pending,1):
            record={"id":tree.id,"ast":tree.to_dict(),"expression":tree.text(),"family":category,
                    "topology":topology(tree),"validated":False,
                    "provenance":{"provider":"deepseek","model":model,"batch":batch_file,"index":index,
                                  "substituted_windows":params,"substituted_anchor":anchor}}
            try:
                raw = grammar.compile(tree).evaluate(panel)
                invalid = bool(raw.isinf().any().item())
                fit_stats = torch.stack([v.pearson(raw)[3] for v in fit_sets.values()])
                fit_ic=fit_stats[:,0]
                fit_mean = float(fit_ic.mean().item())
                direction = 1 if fit_mean>=0 else -1
                observations = {p:v.pearson(raw) for p,v in screen_sets.items()}
                precise = torch.stack([x[3] for x in observations.values()]).cpu().numpy()
                record["direction"] = direction
                record["fit_ic"] = {p:scalar(v) for p,v in zip(POOLS,fit_ic.cpu().numpy())}
                eligible = not invalid and bool((fit_stats[:,3]>0).all()) and all(int(x[3])>0 and (x[:2]*direction>=thresholds[[0,2]]).all()
                                               and x[2]>=thresholds[3] for x in precise)
                validation = {}
                signatures, vectors = [], []
                for (p,section),stats in zip(screen_sets.items(),precise):
                    values,mask,daily,_ = observations[p]
                    rank = section.spearman(values,mask) if eligible else None
                    rank_ic = scalar(daily_summary(rank)[0].item()*direction) if rank is not None else None
                    yearly={}
                    if rank is not None:
                        for year in (2025,2026):
                            sl = np.flatnonzero(eval_dates[screening].year==year)
                            mu,sigma,n = daily_summary(daily[sl])
                            yearly[str(year)] = {"ic":scalar(mu.item()*direction),
                                "rank_ic":scalar(daily_summary(rank[sl])[0].item()*direction),
                                "icir":scalar((mu/sigma).item()*direction),
                                "coverage":scalar((mask[sl].sum()/section.valid[sl].sum()).item()),"days":int(n.item())}
                    validation[p] = {"ic":scalar(stats[0]*direction),"rank_ic":rank_ic,
                       "icir":scalar(stats[1]*direction),"coverage":scalar(stats[2]),"days":int(stats[3]),"years":yearly}
                    if eligible:
                        normalized,*_ = standardize(values,values.isfinite())
                        z = normalized.cpu().numpy()*direction
                        finite = values.isfinite().cpu().numpy()
                        h = hashlib.sha256(np.packbits(finite).tobytes())
                        h.update(np.rint(z*10000).astype("int32").tobytes())
                        signatures.append(h.hexdigest())
                        fit_values = fit_sets[p].take(raw)[samples[1]]
                        fit_z,*_ = standardize(fit_values,fit_values.isfinite())
                        vectors.extend([z[samples[0]].ravel(),fit_z.cpu().numpy().ravel()*direction])
                record["validation"]=validation
                record["validated"]=bool(eligible and all(v["rank_ic"] is not None and v["rank_ic"]>=thresholds[1]
                                                         for v in validation.values()))
                if record["validated"]:
                    record["signal_hashes"]=signatures
                    vector = np.concatenate(vectors).astype(np.float16)
                    np.save(fingerprints/f"{tree.id}.npy",vector)
                    accepted+=1
                elif invalid:
                    record["rejection"]="infinite_output"
            except (ValueError,RuntimeError,FloatingPointError,IndexError,KeyError) as error:
                if "out of memory" in str(error).lower():
                    raise
                record["error"]=f"{type(error).__name__}: {error}"
            out.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
            if number%250==0:
                out.flush()
                print("Scored",len(completed)+number,"/",len(batch),"both pools qualified",accepted,flush=True)
    print("Scoring complete",len(completed)+len(pending),"qualified",accepted,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--prefer-anchors",action="store_true")
    parser.add_argument("--min-batch",type=int,default=0)
    parser.add_argument("--balanced",action="store_true")
    parser.add_argument("--inputs-only",action="store_true")
    command=parser.parse_args()
    config=json.loads(CONFIG.read_bytes())
    if command.inputs_only:
        inputs(config)
    else:
        score(config,command.device,command.limit,command.prefer_anchors,command.min_batch,command.balanced)
