"""Write acceptance tables from the committed local files."""
import json
from collections import Counter

import pandas as pd
import pyarrow.parquet as pq

from assemble import RAWS
from company import PRIVATE, STOCK
from extract import AUDIT, RESEARCH, STORE, TARGET, VAR, dates_summary
from membership import INDEXES, snapshot
from official import ROOT, save_json

DAILY_SOURCE = {"valuation","valuation_legacy","capital_flow_orders","capital_flow_intraday","margin_stock",
                "price_limits","benchmark_price","dws","quote","cdr"}


def historical_checks():
    events = json.loads((ROOT/"parsed_changes.json").read_bytes())
    membership = {name:{} for _,name,_ in INDEXES.values()}
    for pool, dates in membership.items():
        for path in sorted((VAR/pool/"membership").glob("*.parquet")):
            frame = pd.read_parquet(path,columns=["trade_date","code"])
            dates.update({str(d):set(x.code) for d,x in frame.groupby("trade_date")})
    results = []
    for event in events:
        idx = event["index"]
        dates = membership[INDEXES[idx][1]]
        effective = event["effective"]
        row = {k:event[k] for k in ("index","id","publication","effective","notice_url","date_url")}
        if effective not in dates:
            row["status"] = "effective_date_unresolved_or_outside_sample"
        else:
            previous = max((d for d in dates if d<effective),default=None)
            old,new = dates.get(previous,set()),dates[effective]
            outgoing,incoming = set(event["out"]),set(event["in"])
            row.update(status="compared_with_membership",
                       unmatched_out=sorted(outgoing-(old-new)),
                       unmatched_in=sorted(incoming-(new-old)),
                       other_changes=sorted((old^new)-(outgoing|incoming)))
        results.append(row)
    save_json(AUDIT/"official_change_checks.json",results)
    return results


def supplements():
    statuses = {}
    for name in ("quotes","research","research_focus","research_recent","research_target","research_annual"):
        manifest = STORE/f"{name}_manifest.json"
        if manifest.exists():
            statuses.update(json.loads(manifest.read_bytes()))
    known = {**{name:spec[:2] for name,spec in RESEARCH.items()},
             "benchmark_price":("dwd.dailyquote","TradingDay"),
             "dws":("dws.ll_stock_daily_sharing","timestamps"),
             "quote":("dwd.dailyquote","TradingDay"),
             "cdr":("ods_dps_target.lc_stibdailyquote","TradingDay")}
    profile = AUDIT/"database_stock_profiles.json"
    source_stats = {}
    if profile.exists():
        for entry in json.loads(profile.read_bytes()).values():
            if entry.get("profile"):
                source_stats[entry["source"]] = entry["profile"][0]
    additional_profiles = AUDIT/"extra_source_profiles.json"
    if additional_profiles.exists():
        for entry in json.loads(additional_profiles.read_bytes()).values():
            if entry.get("bounds"):
                source_stats.setdefault(entry["source"],entry["bounds"][0])
    catalog_profiles = AUDIT/"database_stock_catalog_checks.json"
    if catalog_profiles.exists():
        for table, entry in json.loads(catalog_profiles.read_bytes()).items():
            if entry.get("bounds"):
                stats = entry["bounds"][0]
                source_stats.setdefault(table, {**stats, "latest":stats["last"]})
    result = []
    for name,(source,time_col) in known.items():
        actual = []
        files = sorted((RAWS/name).glob("*.parquet"))
        committed = [p for p in files if p.with_suffix(".json").exists()]
        preferred = next((x for x in ("all","focused","recent","target") if any(p.stem==x for p in committed)),None)
        for path in committed:
            if preferred is None or preferred==path.stem or (preferred=="target" and path.stem.isdigit()):
                with pq.ParquetFile(path) as f:
                    actual.append(dict(rows=f.metadata.num_rows,**dates_summary(f,time_col)))
        errors = [x["error"]["message"] for k,x in statuses.items()
                  if k.split("/")[0]==name and "error" in x and not (k==name and actual)]
        first = min((x["first"] for x in actual if x["first"]),default=None)
        latest = max((x["last"] for x in actual if x["last"]),default=None)
        target_rows = sum(x["target_rows"] for x in actual)
        source_range = source_stats.get(source,{})
        if target_rows:
            status = "has_target_records"
        elif errors:
            status = "query_failed_or_partial"
        elif name in DAILY_SOURCE and latest and latest[:10] < str(TARGET):
            source_latest = source_range.get("latest") or latest
            status = "source_not_updated_to_target" if source_latest[:10] < str(TARGET) else "no_target_source_record"
        elif latest:
            status = "no_target_event_in_extract"
        else:
            status = "no_matching_records" if actual else "no_committed_extract"
        result.append({"dataset":name,"source":source,"date_field":time_col,
                       "records":sum(x["rows"] for x in actual),"first":first,"latest":latest,
                       "target_rows":target_rows,"status":status,"error":" | ".join(errors),
                       "source_first":source_range.get("first"),
                       "source_latest":source_range.get("latest"),
                       "source_target_rows":source_range.get("target_rows")})
    pd.DataFrame(result).to_csv(AUDIT/"supplement_sources.csv",index=False,encoding="utf-8-sig")
    return result


def catalog_csv(inventory):
    sources = {spec[0]:name for name,spec in RESEARCH.items()}
    rows = []
    for database,items in inventory["clickhouse"]["schemas"].items():
        fields = {}
        for col in items["columns"].get("rows",[]):
            fields.setdefault(col["table"],[]).append(col)
        for table in items["tables"].get("rows",[]):
            name = table["name"]
            qualified = f"{database}.{name}"
            columns = fields.get(name,[])
            time_fields = [c["name"] for c in columns if "Date" in c["type"] or
                           c["name"].lower() in ("timestamps","trade_date","trading_day")]
            classification = "source_selected" if qualified in sources else (
                "stock_candidate" if STOCK.search(name) and not PRIVATE.search(name) else "metadata_only")
            rows.append({"database":database,"table":name,"engine":table["engine"],
                         "purpose":table.get("comment") or sources.get(qualified) or "",
                         "classification":classification,"primary_key":table.get("primary_key"),
                         "candidate_key":table.get("primary_key") or table.get("sorting_key"),
                         "time_fields":json.dumps(time_fields,ensure_ascii=False),
                         "field_count":len(columns)})
    pd.DataFrame(rows).to_csv(AUDIT/"database_inventory_tables.csv",index=False,encoding="utf-8-sig")
    return len(rows)


def report():
    summary = json.loads((AUDIT/"acceptance_summary.json").read_bytes())
    annual = pd.read_csv(AUDIT/"annual_coverage.csv")
    missing = pd.read_csv(AUDIT/"missing_quotes.csv",dtype={"code":str})
    fields = pd.read_csv(AUDIT/"field_coverage.csv")
    events = historical_checks()
    sources = supplements()
    inventory = json.loads((AUDIT/"database_inventory.json").read_bytes())
    count = catalog_csv(inventory)
    mysql = inventory["mysql"]["connection"].get("error",{}).get("message","SELECT 1 通过")
    lines = [
        "# 沪深300和中证500历史股票池验收",
        "",
        f"逻辑查询范围为 2015-01-01 至 {TARGET}（含）。首末实际交易日为 {summary['first']} 和 {summary['last']}。"
        "日频主表按 trade_date 和 code 唯一，交易日采用 Parquet Date32。",
        "",
        "| 股票池 | 成分日 | 匹配行情 | 缺口 | 目标日成分 / 行情 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for pool,t in annual.groupby("pool"):
        q=summary["target"][pool]
        lines.append(f"| {pool} | {t.constituents.sum():,} | {t.matched_quotes.sum():,} | "
                     f"{t.missing_quotes.sum():,} | {q['constituents']} / {q['matched_quotes']} |")
    lines += ["",
              f"成分数异常交易日 {len(summary['daily_count_failures'])}，两池重叠证券日 {len(summary['overlaps'])}。"
              "公司成分区间按纳入日包含、调出日排除展开，按修订时间和 JSID 选择版本。"]
    for idx,(_,pool,size) in INDEXES.items():
        official,_ = snapshot(idx)
        p = pd.read_parquet(VAR/pool/"daily"/"2026.parquet",columns=["trade_date","code"])
        distance = len(set(official.code)^set(p[p.trade_date.eq(TARGET)].code))
        lines.append(f"- {idx} 官网样本标注日 {official.date.iloc[0].date()}，标注日样本 {size} 只。"
                     f"核对已取得的调样边界后，和目标日名单的对称差集为 {distance} 只。")
    confirmed = sum(x["status"] == "compared_with_membership" and not (x["unmatched_in"] or x["unmatched_out"])
                    for x in events)
    lines += [f"- 共解析 {len(events)} 条按指数分组的调样公告事件，其中 {confirmed} 条的公告调入调出均匹配。"
              "公司记录与公告的具体差异、"
              "无法解析的附件和生效日记录于 official_change_checks.json 和 official/ 下。",
              "- 暂无可解析公告覆盖的历史日期使用公司成分区间。官网公告及附件的抓取错误保存在 official/official_inventory.json。",
              "- 公司日历误标的 2026-02-23、2026-05-04 和 2026-05-05 根据上交所休市公告排除。",
              "", "## 逐年行情", "",
              "| 年份 | 交易日 | 沪深300 成分 / 行情 | 中证500 成分 / 行情 |",
              "| --- | ---: | ---: | ---: |"]
    for year,g in annual.groupby("year"):
        p = g.set_index("pool")
        a,b = p.loc["csi300"],p.loc["csi500"]
        lines.append(f"| {year} | {a.trade_days} | {a.constituents:,} / {a.matched_quotes:,} | "
                     f"{b.constituents:,} / {b.matched_quotes:,} |")
    lines += ["","## 行情和字段缺口","",
              "缺行情的成分日保留在主表。missing_quotes.csv 逐条记录日期、代码、状态和证据。"]
    for (code,status),g in missing.groupby(["code","quote_status"]):
        lines.append(f"- {code}，{g.trade_date.min()} 至 {g.trade_date.max()}，{len(g)} 个交易日，{status}。")
    verification = AUDIT/"verification.json"
    if verification.exists():
        tested = json.loads(verification.read_bytes())
        pool_stats = tested["pools"].values()
        partitions = sum(x["partitions"] for x in pool_stats)
        alignments = sum(x.get("validated_disclosure_alignments",0) for x in pool_stats)
        lines += ["",f"独立读回检查通过 {partitions} 个主表分区，包含日期类型、主键、成员范围和上市证券身份。"
                  f"另校验了 {alignments:,} 个非空披露日期，均早于该行交易日。"]
    lines += ["",
        "主行情为 dws.ll_stock_daily_sharing，后备按证券 ID 使用 dwd.dailyquote，"
        "689009 使用 ods_dps_target.lc_stibdailyquote。主表保留未复权价、股或份计量的成交量及元计量的成交额。"
        "2026-11-25 两主行情源的 302132 样本开高低收、昨收、量额逐值一致。"
        "ods_stock 同股同日抽查成交量单位为手，留在原始对照证据。原始百分数字段和派生比例同时保留。",
        "volume_ratio_5d 为当日成交量除以前五个连续交易日的平均成交量，历史成交量按证券 ID 回看。",
        "目标日两估值源的 PE、PB、PS、PCF、总市值和流通市值在 1,374 个可比较证券中有 1,373 个一致。"
        "002837 的差异来自 2026-11-26 的公司源修订，主表采用 11 月 25 日版本。差异证券 ID 见 verification.json。",
        "",
        "后复权价格使用已验证的累计比率因子。2023-06-06 中航电测的因子比约 1.000631，"
        "与上日收盘 / 当日昨收约 1.000636 一致。超出复权源有效日期后的派生值留空。"
        "财报和预告使用披露日后的首个交易日作为可用时点，保留报告期和源修订版本。"
        "三张财报原始表都包含 2026-11-24 的披露记录。源表合并口径的最新披露日均为 2026-10-31。"
        "可识别的 ST 事件有历史标记，无法核实的 ST 状态留空。",
        "",
        "| 目标日字段 | 沪深300 非空 | 中证500 非空 |",
        "| --- | ---: | ---: |",
    ]
    for name,r in fields[fields.year.eq(2026)].pivot(index="field",columns="pool",values="target_populated").iterrows():
        lines.append(f"| {name} | {int(r.csi300)} / 300 | {int(r.csi500)} / 500 |")
    lines += ["","## 公司库和补充表","",
              f"ClickHouse 目录返回 {count:,} 个表和视图条目（含系统对象和不同大小写的元数据模式）。"
              "database_inventory.json 保留字段类型、注释、主键及排序键。"
              "database_inventory_tables.csv 提供表级目录。database_stock_profiles.json 记录选定股票源的实际日期和样本。"
              "mysql_sync 外部引擎无法连接其上游。"
              f"直属 MySQL 在握手阶段关闭连接，驱动错误为 {mysql}。",
              "",
              "原始补充表覆盖两池历史证券的并集，行数包含非成分期间的原始记录。分红、解禁、披露等事件表允许目标日没有事件。"
              "行业和概念快照不用于回填历史分类。按报告期或统计日期保存的源仅作原始明细。",
              "起止日期、目标日条数、硬错误及尚未落盘的结果见 supplement_sources.csv。",
              "",
              "| 补充表 | 实际公司源 | 源最新日 | 落盘最新日 | 行数 | 目标日落盘 | 状态 |",
              "| --- | --- | --- | --- | ---: | ---: | --- |"]
    for s in sources:
        lines.append(f"| {s['dataset']} | {s['source']} | {s['source_latest'] or '—'} | {s['latest'] or '—'} | "
                     f"{s['records']:,} | {s['target_rows']:,} | {s['status']} |")
    if (AUDIT/"stalled_research_downloads.json").exists():
        lines += ["","宽字段下载曾停在部分响应。stalled_research_downloads.json 记录了具体表和发生位置。"
                  "上述行数取自成功落盘并通过读回的文件。"]
    catalog_checks = AUDIT/"database_stock_catalog_checks.json"
    if catalog_checks.exists():
        profiles = json.loads(catalog_checks.read_bytes())
        states = Counter(result["status"] for result in profiles.values())
        lines += ["", f"扩展股票表排查覆盖 {len(profiles)} 个候选，"
                  f"{states['read_only_profile_measured']} 个完成范围和匹配量查询，"
                  f"{states['bounded_query_failed']} 个查询失败，"
                  f"{states['stock_related_identity_or_observation_date_unresolved']} 个待核定业务键或日期。"
                  "database_stock_catalog_checks.json 保留具体表名、样本重复统计和错误。"
                  "样本中同证券同日重复可能对应不同版本或多条事件。"]
    lines += ["","## 基准和权重",""]
    for _,pool,_ in INDEXES.values():
        for name in ("price_official","total_return_official","weights_snapshot"):
            path = VAR/pool/"benchmark"/f"{name}.parquet"
            if path.exists():
                frame = pd.read_parquet(path)
                days = frame["trade_date"] if "trade_date" in frame else frame["日期Date"]
                lines.append(f"- {pool} 的 {name} 有 {len(frame):,} 行，日期 {min(days)} 至 {max(days)}。")
            else:
                lines.append(f"- {pool} 的 {name} 暂无可读文件。")
    lines += ["", "历史逐日权重仍有缺口。官网权重快照按文件本身的日期保留。",
              "公司行为、财务明细和其他一对多的补充源由两池共用，路径公司审计目录的 company/shards/。",
              "逐字段覆盖率见 field_coverage.csv，逐日成员和行情匹配数见 daily_coverage.csv。",
              "复跑方式见 ../tools/csi_history/README.md。"]
    (AUDIT/"acceptance.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    for _,pool,_ in INDEXES.values():
        save_json(VAR/pool/"sources.json",{"daily":"daily/*.parquet","members":"membership/*.parquet",
            "benchmark":"benchmark/","raw":"../csi_history_audit/company/shards/",
            "disclosure_timing":"../csi_history_audit/company/point_in_time/manifest.json",
            "audit":"../csi_history_audit/acceptance.md","key":["trade_date","code"]})
    print(f"Acceptance saved. {count} inventory entries, {len(sources)} source summaries.",flush=True)


if __name__=="__main__":
    report()
