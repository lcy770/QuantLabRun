"""Train the language-guided dual PPO with the revised reward and annual lock."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dual_ppo.paths import LANGUAGE_ASSETS
import argparse
import gc
from pathlib import Path

import torch

import experiments.dual_ppo.redesign_experiment as base
from experiments.dual_ppo.history_run import ROOT, keep_computer_awake
from experiments.dual_ppo.language_guidance_study import OUTPUT

ASSETS = LANGUAGE_ASSETS
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.runtime.io import run_lock, save_json
from single_factor.hierarchical.selection.config import file_hash


def run(args):
    # Source hashes are generated from the shared protocol manifest instead of
    # ad-hoc basenames, because moved modules are now resolved by path.
    keep_computer_awake()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    config, spec = base.prepare(args.pool, "persistence", args.stage, args.batches, args.hours, args.attempts)
    config["device"] = args.device
    guides = (args.guides or ASSETS/"guides.json").resolve()
    library = (args.seeds or ASSETS/f"seeds_{args.pool}.jsonl").resolve()
    editor = (args.editor or OUTPUT/"refined"/args.pool/"denoised_editor.pt").resolve()
    config["initial_library"] = str(library)
    config["lower"].update(proposal_mode="language",proposal_library=str(guides),
                           language_conditioned=True,language_editor_init=str(editor),menu_size=48)
    if args.stage == "smoke":
        config["upper"].update(seed_screen_limit=64,seed_target=12,pool_attempts=4)
    spec.update(device=args.device,language_guidance=dict(guides=str(guides),guide_sha256=file_hash(guides),
                seeds=str(library),seed_sha256=file_hash(library),denoising_checkpoint=str(editor),
                denoising_checkpoint_sha256=file_hash(editor),conditioned=True),
                warm_start="editor adapted by inverse prediction; new seed ID embeddings and fresh optimizers")
    home=(args.output or OUTPUT/"final_joint")/args.stage/args.pool
    home.mkdir(parents=True,exist_ok=True)
    with run_lock(home/"launch"):
        protocol=home/"protocol.json"
        if protocol.exists() and base.read(protocol)!=spec:
            raise ValueError("The existing language-guided run has a different frozen protocol")
        save_json(protocol,spec)
        grammar=Grammar(**config["grammar"])
        initial=base.initial_library(config,grammar)
        base.train(home,config,spec,grammar,initial)
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
        base.annual_verify(home,config,spec,grammar,initial)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",choices=base.POOLS,required=True)
    p.add_argument("--stage",choices=("smoke","ablation","main"),default="smoke")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--batches",type=int)
    p.add_argument("--hours",type=float)
    p.add_argument("--attempts",type=int)
    p.add_argument("--gpu-fraction",type=float,default=.15)
    p.add_argument("--guides",type=Path)
    p.add_argument("--seeds",type=Path)
    p.add_argument("--editor",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.stage=="main":
        args.hours=args.hours or 48.
        args.attempts=args.attempts or 2048
    elif args.stage=="ablation":
        args.batches=args.batches or 12
        args.attempts=args.attempts or 256
    else:
        args.batches=args.batches or 1
        args.attempts=args.attempts or 16
    if args.attempts<=0 or (args.batches is not None and args.batches<=0) or (args.hours is not None and args.hours<=0):
        p.error("All active budgets must be positive")
    run(args)
