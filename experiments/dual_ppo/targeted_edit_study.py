"""Evaluate newly requested DeepSeek edits under equal PPO and mining budgets."""
from __future__ import annotations

import argparse

import torch

from calibrated_dual_per_pool_study import OUTPUT as CALIBRATED
from check_factor_search import search_schedule
from generate_edit_suggestions import OUTPUT as LLM
from history_run import CHECKPOINT, ROOT, keep_computer_awake
from progressive_lower_study import independent_tasks, paired_verify
from strict_coverage_study import POOLS, read_json
from subexpression_editor import attach_menu
from subexpression_study import MENU_SIZE, train_arm, verify
from train_continuation_budget_trial import checkpoint, create_editor, study_inputs, training_fixture
from single_factor.hierarchical.ast import Grammar, Node
from single_factor.hierarchical.comparison_training import seed_all
from single_factor.hierarchical.io import run_lock, save_json, save_torch


OUTPUT = ROOT / "var/experiments/market_dual_csi_targeted_edit_20261218"
NODE_LIMIT = {"csi300":15,"csi500":24}


def run(pool, device, attempts):
    keep_computer_awake()
    torch.set_num_threads(2)
    seed_all(71)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
    config, _, tasks, bank, development, _, _ = study_inputs(pool)
    grammar = Grammar(**{**config["grammar"], "max_nodes":NODE_LIMIT[pool]})
    root = OUTPUT / pool
    with run_lock(root):
        path = root / "comparison.json"
        proposals = read_json(LLM / pool / "proposals.json")
        editor = create_editor(grammar, config, device)
        attach_menu(editor, [Node.from_dict(row["ast"]) for row in proposals], MENU_SIZE, targeted=proposals)
        original = torch.load(CALIBRATED / pool / "rounds_1_cuda" / "results" / CHECKPOINT,
                              map_location="cpu", weights_only=False)
        editor.load_state_dict({name.removeprefix("editor."):value for name,value in original["generator"]["policy"].items()
                                if name.startswith("editor.")})
        fixtures = [training_fixture(task, config, grammar) for task in tasks]
        optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
        report = read_json(path) if path.exists() else dict(pool=pool, device=device, proposals=len(proposals),
                  max_nodes=NODE_LIMIT[pool], attempts=attempts, stages=[], independent={})
        if report["device"] != device or report["attempts"] != attempts:
            raise ValueError("Use the original comparison device and budget")
        bank_ids = {tree.id for tree in bank}
        total = report["stages"][-1]["total_batches"] if report["stages"] else 0
        if total:
            saved = torch.load(root / "training_state.pt", map_location=device, weights_only=True)
            if saved["batches"] != total:
                raise ValueError("Saved targeted model and report counters differ")
            editor.load_state_dict(saved["policy"])
            optimizer.load_state_dict(saved["optimizer"])
        for end in (6,18,30):
            if end <= total:
                continue
            history = train_arm(editor, config, fixtures, bank, end-total, optimizer=optimizer, start_iteration=total)
            monitor = {}
            for task in development:
                schedule = search_schedule(bank, attempts, "subexpression_test", task["name"])
                monitor[task["name"]] = verify(editor, config, grammar, task, schedule, bank_ids)
            report["stages"].append(dict(total_batches=end, training=history, monitoring=monitor))
            if end == 6:
                optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
            save_torch(root / "targeted.pt",checkpoint(editor))
            save_torch(root / "training_state.pt",dict(policy=checkpoint(editor),optimizer=optimizer.state_dict(),batches=end))
            save_json(path,report)
            total = end
            print(pool,"targeted LLM",end,"batches","development passed",
                  sum(len(v["passed"]) for v in monitor.values()),flush=True)
        editor = editor.to("cpu").eval()
        for task in independent_tasks(pool):
            if task["name"] in report["independent"]:
                continue
            schedule = search_schedule(bank, attempts, "subexpression_independent", task["name"])
            result = paired_verify(editor, config, grammar, task, schedule, bank_ids)
            report["independent"][task["name"]] = result
            save_json(path,report)
            print(pool,"targeted",task["name"],{mode:len(row["passed"]) for mode,row in result.items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",choices=POOLS,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--attempts",type=int,default=64)
    args=p.parse_args()
    if args.attempts<1:
        p.error("Attempts must be positive")
    run(args.pool,args.device,args.attempts)
