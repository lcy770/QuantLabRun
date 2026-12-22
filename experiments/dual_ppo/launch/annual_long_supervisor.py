"""Keep both historical long-training workers running and resume failed batches."""
from __future__ import annotations

from experiments.dual_ppo.paths import experiment_source
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from experiments.dual_ppo.annual_long_train import ANNUAL_ATTEMPTS, HOURS, OUTPUT, home_for
from experiments.dual_ppo.history_run import CHECKPOINT, keep_computer_awake, ROOT
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.runtime.io import run_lock, save_json


def safe_read(path):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return {}


def snapshot(home,hours):
    node=home/"results"/CHECKPOINT
    progress=safe_read(node.with_name("progress.json"))
    annual=safe_read(home/"annual_validation/progress.json")
    active=progress.get("costs",{}).get("continuation",0.)
    latest=progress.get("latest_metrics") or {}
    return dict(phase=annual.get("phase",progress.get("phase","preparing")),
                joint_batches=progress.get("continuation_iteration",0),
                lower_batches=progress.get("generator_version"),upper_batches=progress.get("selector_version"),
                training_seconds=active,training_hours=active/3600.,
                percent=min(100.,100.*active/(hours*3600.)),
                latest_task=latest.get("task"),latest_metrics=latest,
                checkpoint=str(node),annual=annual)


def locked(home):
    try:
        with run_lock(home/"launch"):
            return False
    except RuntimeError:
        return True


def launch(pool,hours,attempts):
    home=home_for(pool,hours)
    home.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,"-u",str(experiment_source("annual_long_train.py")),
             "--pool",pool,"--hours",str(hours),"--annual-attempts",str(attempts)]
    with (home/"train.out.log").open("ab") as out,(home/"train.err.log").open("ab") as err:
        return subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


def run(hours,attempts):
    keep_computer_awake()
    with run_lock(OUTPUT/"supervisor"):
        children={}
        retries={pool:0 for pool in POOLS}
        previous={pool:0 for pool in POOLS}
        retry_after={pool:0. for pool in POOLS}
        states={}
        while True:
            for pool in POOLS:
                home=home_for(pool,hours)
                status=snapshot(home,hours)
                completed=status["joint_batches"]
                if completed>previous[pool]:
                    retries[pool]=0
                    previous[pool]=completed
                if (home/"annual_validation/report.json").exists():
                    status["phase"]="complete"
                    states[pool]=status
                    continue
                child=children.get(pool)
                if child is not None and child.poll() is not None:
                    status["last_exit_code"]=child.returncode
                    children.pop(pool)
                    retries[pool]+=1
                    retry_after[pool]=time()+min(120.,15.*retries[pool])
                    child=None
                if child is None and retries[pool]>=4:
                    status["phase"]="blocked_after_retries"
                elif child is None and locked(home):
                    status["worker"]="existing_process"
                elif child is None and time()>=retry_after[pool]:
                    child=launch(pool,hours,attempts)
                    children[pool]=child
                    status["pid"]=child.pid
                    status["worker"]="running"
                elif child is not None:
                    status["pid"]=child.pid
                    status["worker"]="running"
                else:
                    status["worker"]="waiting_to_retry"
                status["retries"]=retries[pool]
                states[pool]=status
            save_json(OUTPUT/"trainer_status.json",dict(updated=datetime.now().astimezone().isoformat(),
                hours_per_pool=hours,annual_attempts_per_pool=attempts,pools=states))
            if all(state["phase"] in {"complete","blocked_after_retries"} for state in states.values()):
                return int(any(state["phase"]!="complete" for state in states.values()))
            sleep(12)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours",type=float,default=HOURS)
    p.add_argument("--annual-attempts",type=int,default=ANNUAL_ATTEMPTS)
    args=p.parse_args()
    if args.hours<=0 or args.annual_attempts<1:
        p.error("Positive duration and evaluation attempts required")
    raise SystemExit(run(args.hours,args.annual_attempts))
