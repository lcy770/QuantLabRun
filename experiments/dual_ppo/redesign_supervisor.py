"""Run both repaired main models in parallel and schedule paired ablations safely."""
from __future__ import annotations

import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"var/experiments/market_dual_csi_reward_critic_20261220"
POOLS=("csi300","csi500")
ARMS=("current","reward","critic","persistence")


def read(path):
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError):return {}


def write(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    temporary.replace(path)


def memory_gib():
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in
                    ("total_phys","available_phys","total_page","available_page","total_virtual","available_virtual","extended")]
    status=Status();status.length=ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):return 0.,0.
    return status.available_phys/1024**3,status.available_page/1024**3


def free_ram_gib():return memory_gib()[0]


class AdoptedProcess:
    """Keep supervising Windows workers launched by a previous supervisor."""
    def __init__(self,pid):
        self.pid=int(pid)
        kernel=ctypes.windll.kernel32
        kernel.OpenProcess.restype=ctypes.c_void_p
        self.handle=kernel.OpenProcess(0x1000,False,self.pid)

    def poll(self):
        if not self.handle:return 1
        code=ctypes.c_ulong()
        if not ctypes.windll.kernel32.GetExitCodeProcess(ctypes.c_void_p(self.handle),ctypes.byref(code)):return 1
        return None if code.value==259 else int(code.value)


def home(job):return OUT/job["stage"]/job["pool"]/job["arm"]


def launch(job):
    folder=home(job);folder.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,"-u",str(ROOT/"experiments/dual_ppo/redesign_experiment.py"),"--pool",job["pool"],
             "--arm",job["arm"],"--stage",job["stage"]]
    env=os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str,(ROOT,ROOT/"backend",ROOT/"experiments/dual_ppo"))),
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with (folder/"worker_stdout.log").open("ab") as out,(folder/"worker_stderr.log").open("ab") as err:
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
        if job["stage"]=="ablation":flags|=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0)
        return subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=flags)


def summarize(jobs):
    result=[]
    for job in jobs:
        row={**job,"progress":read(home(job)/"progress.json"),"annual":read(home(job)/"annual_validation/progress.json")}
        report=read(home(job)/"annual_validation/report.json")
        if report:row["result"]={k:report[k] for k in ("attempts","g_qualified","annual_passed","duplicate_attempts","combination")}
        result.append(row)
    write(OUT/"supervisor_status.json",dict(updated=datetime.now().astimezone().isoformat(),pid=os.getpid(),free_ram_gib=round(free_ram_gib(),2),jobs=result))
    lines=[]
    for j in result:
        progress=j["progress"];annual=j["annual"];r=j.get("result",{})
        h=f"{progress.get('training_hours',0):.2f}/48 h" if j["stage"]=="main" else f"{progress.get('joint_batches',0)}/12 批"
        aa=f"{annual.get('attempts',0)}/{2048 if j['stage']=='main' else 256}"
        lines.append(f"<tr><td>{j['stage']}</td><td>{j['pool']}</td><td>{j['arm']}</td><td>{j['phase']}</td><td>{h}</td><td>{aa}</td><td>{r.get('g_qualified','—')}</td><td>{r.get('annual_passed','—')}</td><td>{r.get('duplicate_attempts','—')}</td></tr>")
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="20"><title>QuantLab 双层 PPO 修订实验</title><style>body{font:15px/1.5 Microsoft YaHei,Arial;background:#f3f6fa;color:#243b53;margin:36px}table{background:white;border-collapse:collapse;width:100%}th,td{padding:14px;border-bottom:1px solid #e5e9ef;text-align:left}th{background:#e7edf4}h1{font-size:25px}</style><h1>双层 PPO 修订实验</h1><p>四组递进对照均为每池12个联合训练批次、256次年度搜索。正式新模型每池48小时、2,048次年度搜索。</p><table><tr><th>实验</th><th>股票池</th><th>版本</th><th>状态</th><th>训练进度</th><th>年度搜索</th><th>初筛达标</th><th>年度达标</th><th>重复数</th></tr>'''+"".join(lines)+"</table><p>更新时间 "+datetime.now().strftime("%Y-%m-%d %H:%M:%S")+"</p></html>"
    temporary=OUT/"summary.html.tmp";temporary.write_text(html,encoding="utf-8");temporary.replace(OUT/"summary.html")


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).with_name("redesign_experiment.py"),Path(__file__).with_name("redesign_objective.py"))}
    for pool in POOLS:
        folder=OUT/"smoke"/pool/"persistence"
        if not (folder/"annual_validation/report.json").is_file() or read(folder/"protocol.json").get("source_code_sha256")!=source:
            raise RuntimeError(f"Latest smoke validation for {pool} must finish first")
    old=read(OUT/"supervisor_status.json")
    prior={(j["stage"],j["pool"],j["arm"]):j for j in old.get("jobs",[])}
    jobs=[dict(stage="main",pool=pool,arm="persistence",phase="pending",retries=0) for pool in POOLS]
    jobs.extend(dict(stage="ablation",pool=pool,arm=arm,phase="pending",retries=0) for arm in ARMS for pool in POOLS)
    children={}
    for i,job in enumerate(jobs):
        previous=prior.get((job["stage"],job["pool"],job["arm"]),{})
        if previous.get("phase")=="running" and previous.get("pid"):
            process=AdoptedProcess(previous["pid"])
            if process.poll() is None:
                children[i]=process;job.update(phase="running",pid=process.pid,retries=previous.get("retries",0))
    while True:
        for i,job in enumerate(jobs):
            if (home(job)/"annual_validation/report.json").exists():
                job["phase"]="complete";continue
            p=children.get(i)
            if p is not None:
                if p.poll() is None:
                    job["phase"]="running";continue
                del children[i];job["exit_code"]=p.returncode;job["retries"]+=1
                job["phase"]="retrying" if job["retries"]<=2 else "failed"
            if job["phase"] in ("failed","complete"):continue
            if job["stage"]=="ablation":
                if any(jobs[k]["stage"]=="ablation" and proc.poll() is None for k,proc in children.items()):continue
                previous=[j for j in jobs[:i] if j["stage"]=="ablation"]
                if any(j["phase"] not in ("complete","failed") for j in previous):continue
                if any(j["stage"]=="main" and j["phase"] not in ("running","complete","failed") for j in jobs):
                    job["phase"]="waiting_for_main_start";continue
                # Commit headroom is important on this 16-GiB workstation with a 30-GiB pagefile.
                physical,commit=memory_gib()
                if physical<.7 or commit<5.:
                    job["phase"]="waiting_for_ram";continue
            elif free_ram_gib()<.8:
                job["phase"]="waiting_for_ram";continue
            p=launch(job);children[i]=p;job.update(phase="running",pid=p.pid)
        try:summarize(jobs)
        except PermissionError:pass
        if all(j["phase"] in ("complete","failed") for j in jobs):return
        sleep(15)


if __name__=="__main__":run()
