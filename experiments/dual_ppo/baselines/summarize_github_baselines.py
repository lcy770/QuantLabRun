"""Render the measured baseline results without rerunning a model."""
from __future__ import annotations

import csv
import html
import json
import argparse
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep


from experiments.dual_ppo.paths import ROOT
OUT=ROOT/"var/experiments/github_baselines_annual_20261218"
ANNUAL=ROOT/"var/experiments/market_dual_csi_long_annual_20261218"
METHODS={"quantlab":"双层 PPO（冻结短训模型）", "alphagen_closed":"AlphaGen（长度约束适配）",
         "alphaforge":"AlphaForge（因子生成阶段）", "random":"完全随机生成", "alphagen":"AlphaGen（原始掩码诊断）"}
POOLS={"csi300":"沪深300", "csi500":"中证500"}


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError,json.JSONDecodeError,PermissionError):
        return None


def results(output, formal=False):
    rows=[]
    status=read(output/"supervisor_status.json") or {}
    states={(j["pool"],j["method"]):j["phase"] for j in status.get("jobs",[])}
    for pool in POOLS:
        for method,name in METHODS.items():
            if formal and method in {"quantlab","alphagen"}:
                continue
            base=output/pool/method
            result=read(base/"report.json")
            if result is None:
                if formal:
                    progress=read(base/"progress.json") or {}
                    training=read(base/"training.json") or []
                    phase=states.get((pool,method),"pending")
                    label="失败" if phase=="failed" else "排队中" if phase=="pending" else (
                        f"训练 {len(training)}/125 窗口" if progress.get("phase")=="training" else "搜索中")
                    rows.append(dict(pool=pool,method=name,status=label,
                                     training_windows=len(training),training_attempts=sum(r["attempts"] for r in training),
                                     attempts=progress.get("attempts",0),g_qualified=progress.get("g_qualified"),link=""))
                continue
            formulas=set()
            for line in (base/"attempts.jsonl").read_text(encoding="utf-8").splitlines():
                formula=json.loads(line)["formula"]
                if formula:
                    formulas.add(formula)
            rows.append(dict(pool=pool,method=name,status="完成",training_attempts=result["training_attempts"],
                             attempts=result["attempts"],valid_syntax=result["valid_syntax"],unique_formulas=len(formulas),
                             g_qualified=result["g_qualified"],annual_passed=result["annual_passed"],
                             annual_pass_rate=result["annual_passed"]/result["attempts"],
                             gpu_mib=result["peak_gpu_mib"],mining_seconds=result["mining_seconds"],
                             total_seconds=result["total_seconds"],link=(base/"report.json").relative_to(OUT).as_posix()))
        if formal:
            path=ANNUAL/pool/"hours_48/annual_validation/report.json"
            result=read(path)
            state=(read(ANNUAL/"trainer_status.json") or {}).get("pools",{}).get(pool,{})
            progress=read(path.with_name("progress.json")) or {}
            rows.append(dict(pool=pool,method="双层 PPO（48小时长训练）",status="完成" if result else f"长训练 {state.get('training_hours',0):.2f}/48 小时" if not progress else "年度验证中",
                             attempts=result["attempts"] if result else 0,
                             g_qualified=result["g_qualified"] if result else None,
                             annual_passed=result["annual_passed"] if result else None,
                             annual_pass_rate=result["annual_passed"]/result["attempts"] if result else None,
                             link=path.as_uri() if result else ""))
    return rows


def write_report():
    pilot=results(OUT)
    formal=results(OUT/"formal_2048",formal=True)
    fields=["pool","method","status","training_windows","training_attempts","attempts","valid_syntax",
            "unique_formulas","g_qualified","annual_passed","annual_pass_rate","gpu_mib","mining_seconds","total_seconds","link"]
    with (OUT/"comparison_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["experiment",*fields])
        writer.writeheader()
        writer.writerows([dict(experiment=name,**row) for name,rows in (("pilot_256",pilot),("formal_2048",formal)) for row in rows])

    def display(value):
        return "—" if value is None else html.escape(str(value))

    def table(rows):
        cells=[]
        for row in rows:
            detail=f'<a href="{html.escape(row["link"],quote=True)}">因子及指标</a>' if row.get("link") else "—"
            rate=row.get("annual_pass_rate")
            values=[POOLS[row["pool"]],row["method"],row["status"],row.get("training_attempts"),row.get("attempts"),
                    row.get("valid_syntax"),row.get("unique_formulas"),row.get("g_qualified"),row.get("annual_passed"),
                    f"{rate:.2%}" if rate is not None else None]
            cells.append("<tr>"+"".join(f"<td>{display(value)}</td>" for value in values)+f"<td>{detail}</td></tr>")
        headers=["股票池","算法","状态","外部训练尝试","搜索尝试","文法有效","不同公式","初筛达标","年度达标","年度达标率","详情"]
        return "<table><thead><tr>"+"".join(f"<th>{v}</th>" for v in headers)+"</tr></thead><tbody>"+"".join(cells)+"</tbody></table>"

    report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30">
<title>QuantLab · GitHub 基线对照</title><style>
body{{font:15px/1.65 'Microsoft YaHei',Arial,sans-serif;background:#f4f6fa;color:#15243a;margin:0}}main{{max-width:1260px;margin:36px auto;padding:0 24px}}h1{{font-size:28px;margin-bottom:8px}}h2{{font-size:20px;margin:32px 0 12px}}.card{{background:white;border:1px solid #e1e7ef;border-radius:12px;padding:18px;overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{padding:12px 10px;text-align:right;border-bottom:1px solid #e6ebf1}}th{{font-size:13px;color:#516278;background:#edf2f8}}td:nth-child(-n+3),th:nth-child(-n+3){{text-align:left}}td:nth-child(9){{font-weight:bold;color:#176d61}}a{{color:#1869aa}}p{{margin:8px 0}}small{{color:#5a6d84}}.stats{{display:flex;flex-wrap:wrap;gap:16px}}.stat{{flex:1;min-width:180px;background:white;padding:16px;border-radius:10px;border:1px solid #e1e7ef}}.stat strong{{font-size:25px;display:block}}</style>
<main><h1>双层 PPO 与 GitHub 开源因子挖掘算法对照</h1><small>相同股票池、同一年度验证区间、相同搜索尝试数 · 更新于 {datetime.now():%Y-%m-%d %H:%M:%S}</small>
<div class="stats"><div class="stat"><small>双层 PPO 年度达标（短训对照）</small><strong>{sum(r.get('annual_passed',0) for r in pilot if r['method']==METHODS['quantlab'])}</strong></div><div class="stat"><small>随机生成年度达标（短训对照）</small><strong>{sum(r.get('annual_passed',0) for r in pilot if r['method']==METHODS['random'])}</strong></div><div class="stat"><small>年度检验期</small><strong>242 个交易日</strong>2025-10-29 — 2026-10-28</div></div>
<h2>已完成的短训对照 · 每种算法每池 256 次</h2><div class="card">{table(pilot)}</div>
<p>外部模型各在六个历史训练窗口完成 768 次训练尝试。双层 PPO 使用之前选定的冻结模型，训练预算存在差异。AlphaForge 使用官方生成器、预测器、掩码及损失的本地面板适配版本，当前对照仅比较因子生成。AlphaGen 使用官方 LSTM-PPO 与因子池 MSE，长度约束版本适配 80 个字段。</p>
<h2>正式对照 · 每种算法每池 2,048 次</h2><div class="card">{table(formal)}</div>
<p>正式外部训练覆盖全部 125 个历史窗口，每窗口 128 次尝试。双层 PPO 长训练结束后使用同一年度验证和 2,048 次搜索。<a href="formal_2048/supervisor_status.json">正式任务实时状态（JSON）</a>。</p>
<h2>统一有效性判定</h2><div class="card"><p>方向拟合期 2025-04-30 — 2025-05-30；搜索期 2025-07-01 — 2025-07-28；组合验证期 2025-08-26 — 2025-09-22。</p><p>年度验证期 2025-10-29 — 2026-10-28，最后一批标签成熟于 2026-11-25。IC ≥ 0.03，RankIC ≥ 0.02，ICIR ≥ 0.15，覆盖率 ≥ 85%。起始库已有公式及重复信号按统一标准过滤。验证时冻结公式及方向。</p><p>此前部分模型选择实验使用过年度区间内的数据，因此年度结果属于已知历史上的开发对照。短训样本有限，尚不能据此确定算法优劣。年度达标指标为单因子 IC 系列量化指标。</p></div>
</main></html>'''
    temporary=OUT/"comparison_summary.html.tmp"
    temporary.write_text(report,encoding="utf-8")
    temporary.replace(OUT/"comparison_summary.html")
    return all(row["status"] in {"完成","失败"} for row in formal)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    end=monotonic()+72*3600
    while True:
        try:
            completed=write_report()
        except PermissionError:
            completed=False
        if not args.watch or completed or monotonic()>=end:
            break
        sleep(30)
