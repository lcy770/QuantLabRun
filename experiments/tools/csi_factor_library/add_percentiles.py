"""Add observable daily percentiles on the same-day union of both index pools."""
import json
import pandas as pd
import numpy as np

from generate import CONFIG, OUTPUT, save

BASE = [
    "volume","amount","TurnoverRate","daily_return","gap_return","relative_range","close_location",
    "earnings_yield","book_to_price","sales_to_price","cashflow_to_price","dividend_yield",
    "return_on_assets","operating_margin","gross_margin","asset_turnover","cash_to_assets",
    "liabilities_to_assets","current_ratio","operating_cash_to_assets","capex_to_assets",
    "log_mcap","log_floatcap","free_float_ratio",
]


def percentile_fields(data):
    data["free_cashflow_to_assets"]=data["operating_cash_to_assets"]-data["capex_to_assets"]
    actual_members=data["csi300"]|data["csi500"]
    added=["free_cashflow_to_assets"]
    for name in [*BASE,"free_cashflow_to_assets"]:
        key="pct_"+name
        eligible=np.where(actual_members,data[name],np.nan)
        data[key]=pd.DataFrame(eligible).rank(axis=1,pct=True,method="average").to_numpy(dtype="float32")
        added.append(key)
    return added


def add_fields():
    path=OUTPUT/"panel.npz"
    data=dict(np.load(path))
    added = percentile_fields(data)
    config=json.loads(CONFIG.read_bytes())
    config["grammar"]["fields"]=list(dict.fromkeys(config["grammar"]["fields"]+added))
    staging=OUTPUT/"panel_percentiles.building.npz"
    np.savez_compressed(staging,**data)
    staging.replace(path)
    save(CONFIG,config)
    manifest=json.loads((OUTPUT/"panel_manifest.json").read_bytes())
    manifest["percentiles"]="average-tie daily percentiles among observed securities in the point-in-time union of CSI300 and CSI500"
    for pool in ("csi300","csi500"):
        for name in added:
            manifest["feature_coverage"][pool][name]=float((np.isfinite(data[name])&data[pool]).sum()/data[pool].sum())
    save(OUTPUT/"panel_manifest.json",manifest)
    print("Expanded grammar",len(config["grammar"]["fields"]),"fields",flush=True)


if __name__=="__main__":
    add_fields()
