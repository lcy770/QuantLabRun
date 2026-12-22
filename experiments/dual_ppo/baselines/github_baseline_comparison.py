"""Run pinned upstream factor miners against the QuantLab annual protocol.

Each invocation owns one pool and one method. Upstream packages have the same
module names, so AlphaGen and AlphaForge run in separate Python processes.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from enum import IntEnum
import gc
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.annual_long_train import OUTPUT as ANNUAL, LongGenerator, monthly_ic, selector_for
from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks
from experiments.dual_ppo.history_run import ROOT, compact_task
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.runtime.io import save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator, daily_correlation
from single_factor.hierarchical.selection.search import CandidatePool, StartBank, build_candidate_pool, select_members


OUTPUT = ROOT / "var/experiments/github_baselines_annual_20261218"
EXTERNAL = ROOT / "var/external_baselines"
TRAIN_WINDOWS = (0, 24, 49, 74, 99, 124)
METHODS = ("alphagen", "alphagen_closed", "alphaforge", "random", "quantlab")
COMMITS = {"alphagen": "259687e8f316994426416c530a94842a2fe6405e",
           "alphaforge": "d0cfc27df23c60f271bc885fd43027b86b787746"}
OP_MAP = {"Abs": "abs", "Sign": "sign", "Log": "log", "Add": "add", "Sub": "sub",
          "Mul": "mul", "Div": "div", "Greater": "max", "Less": "min", "Ref": "delay",
          "Mean": "ts_mean", "Std": "ts_std", "Var": "ts_var", "Delta": "delta",
          "Corr": "ts_corr", "Cov": "ts_covariance", "Rank": "ts_rank",
          "ts_mean": "ts_mean", "ts_std": "ts_std", "ts_var": "ts_var", "ts_delta": "delta",
          "ts_corr": "ts_corr", "ts_cov": "ts_covariance", "ts_rank": "ts_rank"}


def upstream(method, grammar):
    """Adapt the upstream token vocabulary to the local 80-field panel."""
    sys.path.insert(0, str(EXTERNAL / "deps"))
    sys.path.insert(0, str(EXTERNAL / method))
    import alphagen_qlib.stock_data as stock_data
    stock_data.FeatureType = IntEnum("FeatureType", {field: i for i, field in enumerate(grammar.fields)})
    import alphagen.config as config
    import alphagen.data.expression as expression
    config.OPERATORS = [op for op in config.OPERATORS if OP_MAP.get(op.__name__) in grammar.operators]
    config.DELTA_TIMES = list(grammar.windows)
    config.CONSTANTS = list(grammar.constants)
    config.MAX_EXPR_LENGTH = grammar.max_nodes if method == "alphagen" else 20
    return expression, [op.__name__ for op in config.OPERATORS]


def convert(expr, grammar, module):
    def read(item):
        if isinstance(item, module.Feature):
            return Node(item._feature.name)
        if isinstance(item, module.Constant):
            return Node("constant", value=float(item.value if hasattr(item, "value") else item._value))
        symbol = OP_MAP[type(item).__name__]
        if isinstance(item, module.PairRollingOperator):
            children = (read(item._lhs), read(item._rhs), Node("window", value=int(item._delta_time)))
        elif isinstance(item, module.RollingOperator):
            children = (read(item._operand), Node("window", value=int(item._delta_time)))
        elif isinstance(item, module.BinaryOperator):
            children = (read(item._lhs), read(item._rhs))
        else:
            children = (read(item._operand),)
        return Node(symbol, children)
    try:
        return grammar.validate(read(expr))
    except (AttributeError, KeyError, ValueError, TypeError):
        return None


def closable_mask(builder, mask, token_for, remaining, module):
    """Reserve enough postfix slots to reduce the stack to a complete formula."""
    from alphagen.data.tokens import OperatorToken, ConstantToken, DeltaTimeToken, SequenceIndicatorToken
    if builder.is_valid() and remaining < 0:
        result = np.zeros_like(mask)
        result[-1] = True
        return result
    result = mask.copy()
    n = len(builder.stack)
    for i in np.flatnonzero(mask):
        token = token_for(int(i))
        if isinstance(token, SequenceIndicatorToken):
            continue
        if isinstance(token, OperatorToken):
            needed = n-token.operator.n_args()
        elif isinstance(token, ConstantToken):
            needed = n if n else 2
        elif isinstance(token, DeltaTimeToken):
            needed = n
        else:
            needed = n
        if needed > remaining:
            result[i] = False
    return result if result.any() else mask


class Mining:
    def __init__(self, evaluator, known, directory, budget):
        self.evaluator = evaluator
        self.known = known
        self.directory = directory
        self.budget = budget
        self.pool = CandidatePool(64)
        self.attempts = self.valid = self.existing = self.eligible = 0
        self.started = perf_counter()
        self.log = directory / "attempts.jsonl"

    def add(self, tree):
        self.attempts += 1
        candidate, eligible = self.evaluator.assess(tree, f"attempt_{self.attempts}") if tree else (None, False)
        self.valid += int(tree is not None)
        self.existing += int(tree is not None and tree.id in self.known)
        self.eligible += int(eligible)
        proposal = {"candidate": candidate, "eligible": eligible and tree.id not in self.known}
        self.pool.add(proposal)
        with self.log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"attempt": self.attempts, "formula": tree.text() if tree else None,
                                     "eligible": bool(eligible), "accepted": proposal["accepted"]}) + "\n")
        if self.attempts % 32 == 0 or self.attempts == self.budget:
            self.progress()

    def progress(self):
        save_json(self.directory / "progress.json", {"phase": "mining", "attempts": self.attempts,
                  "budget": self.budget, "valid_syntax": self.valid, "existing_library": self.existing,
                  "g_qualified": len(self.pool.discoveries), "elapsed_seconds": perf_counter()-self.started})
        print(self.directory.parent.name, self.directory.name, "mining", self.attempts, "/", self.budget,
              "qualified", len(self.pool.discoveries), flush=True)


def evaluator_for(task, grammar, config, feedback=False):
    return SelectionEvaluator(grammar, compact_task(task, config, with_feedback=feedback), config)


def train_alphagen(grammar, config, tasks, task, directory, budget, training_attempts, known, closed=False):
    expression, operators = upstream("alphagen", grammar)
    from alphagen.data.calculator import AlphaCalculator
    from alphagen.models.linear_alpha_pool import MseAlphaPool
    from alphagen.rl.env.wrapper import AlphaEnvWrapper, AlphaEnvCore, MAX_EXPR_LENGTH
    from alphagen.rl.policy import LSTMSharedNet
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback

    class Env(AlphaEnvWrapper):
        def action_masks(self):
            mask = super().action_masks()
            if closed:
                return closable_mask(self.env._builder, mask, self.action_to_token,
                                     MAX_EXPR_LENGTH-len(self.env._tokens)-1, expression)
            return mask

    def make_env(pool):
        return Env(AlphaEnvCore(pool, device=torch.device("cuda")))

    class Calculator(AlphaCalculator):
        def __init__(self, evaluator):
            self.evaluator = evaluator

        def segment(self, expr):
            node = convert(expr, grammar, expression)
            if node is None:
                raise expression.OutOfDataRangeError()
            return self.evaluator.segment(node, "search")

        def calc_single_IC_ret(self, expr):
            return self.segment(expr)[3]["ic"]

        def calc_single_rIC_ret(self, expr):
            return self.segment(expr)[3]["rank_ic"]

        def calc_mutual_IC(self, first, second):
            return float(np.nanmean(daily_correlation(self.segment(first)[0], self.segment(second)[0])))

        def calc_pool_IC_ret(self, exprs, weights):
            value = sum(self.segment(expr)[1]*float(weight) for expr, weight in zip(exprs, weights))
            return float(np.nanmean(daily_correlation(value, self.evaluator.panels["search"].target)))

        def calc_pool_rIC_ret(self, exprs, weights):
            from single_factor.hierarchical.evaluation.metrics import prediction_rank_ic
            value = sum(self.segment(expr)[1]*float(weight) for expr, weight in zip(exprs, weights))
            return prediction_rank_ic(value, self.evaluator.panels["search"].target)

        def calc_pool_all_ret(self, exprs, weights):
            return self.calc_pool_IC_ret(exprs, weights), self.calc_pool_rIC_ret(exprs, weights)

    class Pool(MseAlphaPool):
        def __init__(self, evaluator, mining=None):
            # Upstream's own closed-form MSE optimizer when l1_alpha == 0.
            super().__init__(capacity=64, calculator=Calculator(evaluator), l1_alpha=0., device=torch.device("cpu"))
            self.mining = mining
            self.last = None

        def try_new_expr(self, expr):
            self.last = convert(expr, grammar, expression)
            if self.mining is not None:
                return 0.
            if self.last is None:
                return 0.
            return super().try_new_expr(expr)

    class Counter(BaseCallback):
        def __init__(self, count):
            super().__init__()
            self.limit, self.count, self.rewards = count, 0, []

        def _on_step(self):
            if self.locals["dones"][0]:
                self.count += 1
                self.rewards.append(float(self.locals["rewards"][0]))
            return self.count < self.limit

    config = dict(config, signal_cache_size=96)
    model, history = None, []
    previous = directory/"training.json"
    if previous.exists() and (directory/"model.zip").exists():
        history=json.loads(previous.read_text(encoding="utf-8"))
        if any(row["task"]!=tasks[i]["name"] or row["attempts"]!=training_attempts for i,row in enumerate(history)):
            raise ValueError("AlphaGen training checkpoint does not match the requested budget")
        model=MaskablePPO.load(directory/"model",device="cuda")
    for index, historical in enumerate(tasks):
        if index<len(history):
            continue
        evaluator = evaluator_for(historical, grammar, config)
        env = make_env(Pool(evaluator))
        if model is None:
            model = MaskablePPO("MlpPolicy", env, gamma=1., ent_coef=.01, n_steps=128,
                                batch_size=128, n_epochs=4, seed=0, device="cuda", verbose=0,
                                policy_kwargs=dict(features_extractor_class=LSTMSharedNet,
                                features_extractor_kwargs=dict(n_layers=2,d_model=128,dropout=.1,device=torch.device("cuda"))))
        else:
            model.set_env(env)
        counter = Counter(training_attempts)
        model.learn(total_timesteps=10_000_000, reset_num_timesteps=False, callback=counter)
        history.append(dict(task=historical["name"], attempts=counter.count,
                            mean_reward=float(np.mean(counter.rewards)), pool_size=env.env.pool.size))
        model.save(directory/"model")
        save_json(directory/"training.json", history)
        print("AlphaGen train", index+1, "/", len(tasks), history[-1], flush=True)
    mining = Mining(evaluator_for(task, grammar, config), known, directory, budget)
    pool = Pool(mining.evaluator, mining)
    env = make_env(pool)
    state, _ = env.reset()
    while mining.attempts < budget:
        pool.last = None
        done = False
        while not done:
            action, _ = model.predict(state, action_masks=env.action_masks(), deterministic=False)
            state, _, done, truncated, _ = env.step(int(action))
            done = done or truncated
        mining.add(pool.last)
        state, _ = env.reset()
    return mining, dict(operators=operators, training_attempts=sum(x["attempts"] for x in history),
                        pool_optimizer="upstream unregularized MSE least squares", model="upstream LSTM MaskablePPO",
                        closure_mask=closed)


def train_alphaforge(grammar, config, tasks, task, directory, budget, training_attempts, known):
    expression, operators = upstream("alphaforge", grammar)
    from alphagen.rl.env.wrapper import SIZE_ACTION, action2token
    # The original predictor file also imports sklearn and TensorBoard for its
    # optional training helpers. Load its unmodified network class without those
    # helpers. The current adapter supplies the fixed-budget training loop.
    import gan
    package = ModuleType("gan.network")
    package.__path__ = [str(EXTERNAL/"alphaforge/gan/network")]
    sys.modules["gan.network"] = package
    from gan.network.generater import NetG_DCGAN
    from gan.network.masker import NetM
    from gan.network.loss import get_losses
    from gan.utils.builder import Builders
    import torch.nn.functional as F
    source = EXTERNAL/"alphaforge/gan/network/predictor.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    definition = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="NetP")
    namespace = {"torch":torch,"nn":torch.nn}
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(source),"exec"),namespace)
    NetP = namespace["NetP"]

    original_mask = Builders.action_masks

    def length_mask(self, index):
        mask = original_mask(self,index)
        if self.builders_done[index]:
            return mask
        return closable_mask(self.builders[index],mask,action2token,
                             min(grammar.max_nodes,19)-len(self.builders_tokens[index])-1,expression)

    Builders.action_masks = length_mask

    device = torch.device("cuda")
    generator = NetG_DCGAN(SIZE_ACTION, 100, 20, 128).to(device)
    masker = NetM(20, SIZE_ACTION).to(device)
    predictor = NetP(SIZE_ACTION, 128, 20).to(device)
    g_optim = torch.optim.Adam(generator.parameters(), lr=.001)
    p_optim = torch.optim.Adam(predictor.parameters(), lr=.001)
    weights = SimpleNamespace(l_simi=10., l_simi_thresh=.4, l_pred=1., l_potential=10.,
                              l_potential_thresh=.4, l_potential_epsilon=1e-7, l_entropy=0.)
    history, all_x, all_y = [], [], []
    state_path=directory/"model.pt"
    if state_path.exists():
        state=load_checkpoint(state_path,map_location="cpu")
        if "history" in state:
            history,all_x,all_y=state["history"],state["inputs"],state["targets"]
            if any(row["task"]!=tasks[i]["name"] or row["attempts"]!=training_attempts for i,row in enumerate(history)):
                raise ValueError("AlphaForge training checkpoint does not match the requested budget")
            generator.load_state_dict(state["generator"])
            predictor.load_state_dict(state["predictor"])
            g_optim.load_state_dict(state["g_optim"])
            p_optim.load_state_dict(state["p_optim"])

    def decode(size, random=False):
        with torch.no_grad():
            generator.eval()
            logits = torch.randn(size, 20, SIZE_ACTION, device=device) if random else generator(torch.randn(size, 100, device=device))
            masked, _, builders = masker(logits)
            tokens = masked.argmax(-1).cpu()
            nodes = [convert(builder.get_tree(), grammar, expression) if builder.is_valid() else None
                     for builder in builders.builders]
            return tokens, nodes

    def score(evaluator, node):
        if node is None:
            return 0.
        metrics = evaluator.segment(node, "search")[3]
        return abs(metrics["ic"]) if metrics["coverage"] >= .8 and np.isfinite(metrics["ic"]) else 0.

    for index, historical in enumerate(tasks):
        if index<len(history):
            continue
        evaluator = evaluator_for(historical, grammar, config)
        x, y = [], []
        for start in range(0, training_attempts, 32):
            count = min(32, training_attempts-start)
            tokens, nodes = decode(count, random=index == 0 or start == 0)
            x.append(tokens)
            y.extend(score(evaluator, node) for node in nodes)
        all_x.append(torch.cat(x))
        all_y.extend(y)
        inputs = F.one_hot(torch.cat(all_x), SIZE_ACTION).float()
        targets = torch.tensor(all_y, dtype=torch.float32).reshape(-1, 1)*100.
        predictor.train()
        for epoch in range(8):
            for indices in torch.randperm(len(targets)).split(32):
                p_optim.zero_grad()
                loss = F.mse_loss(predictor(inputs[indices].to(device)), targets[indices].to(device))
                loss.backward()
                p_optim.step()
        predictor.eval()
        generator.train()
        for param in predictor.parameters():
            param.requires_grad_(False)
        for _ in range(8):
            g_optim.zero_grad()
            features = []
            for _ in range(2):
                masked, _, _ = masker(generator(torch.randn(32,100,device=device)))
                onehot = F.gumbel_softmax(masked, hard=True, dim=-1)
                pred, latent = predictor(onehot, latent=True)
                features.append((onehot, pred, latent))
            loss = get_losses({f"{name}_{i+1}": feature[j] for i, feature in enumerate(features)
                               for j, name in enumerate(("onehot_tensor", "pred", "latent"))}, weights)
            loss.backward()
            g_optim.step()
        for param in predictor.parameters():
            param.requires_grad_(True)
        history.append(dict(task=historical["name"], attempts=len(y), mean_abs_ic=float(np.mean(y)),
                            generator_loss=float(loss.detach()), nonzero_scores=int(np.count_nonzero(y))))
        save_torch(state_path, dict(generator=generator.state_dict(), predictor=predictor.state_dict(),
                                   g_optim=g_optim.state_dict(),p_optim=p_optim.state_dict(),history=history,
                                   inputs=all_x,targets=all_y))
        save_json(directory/"training.json", history)
        print("AlphaForge train", index+1, "/", len(tasks), history[-1], flush=True)
        del evaluator
    mining = Mining(evaluator_for(task, grammar, config), known, directory, budget)
    while mining.attempts < budget:
        _, nodes = decode(min(32,budget-mining.attempts))
        for node in nodes:
            mining.add(node)
    return mining, dict(operators=operators, training_attempts=sum(x["attempts"] for x in history),
                        model="upstream DCGAN, predictor, grammar masker and generator loss; mining stage only",
                        closure_mask=True)


def mine_local(method, grammar, config, task, directory, budget, initial, parent):
    known = {tree.id for tree in initial}
    mining = Mining(evaluator_for(task, grammar, config), known, directory, budget)
    if method == "random":
        rng = Random(0)
        for _ in range(budget):
            mining.add(grammar.sample(rng))
        return mining, dict(training_attempts=0, model="untrained random formula grammar")
    generator = LongGenerator(grammar, config)
    selector = selector_for("upper_ppo", grammar, config)
    state = load_checkpoint(parent, map_location="cpu")
    generator.restore(state["generator"])
    selector.restore(state["selector"])
    generator.policy.eval()
    selector.policy.eval()
    bank = StartBank(initial)
    for start in range(0,budget,32):
        _, proposals, report = build_candidate_pool(generator, mining.evaluator, bank, config,
            Random(start), 1., task, min(32,budget-start),f"baseline_{start}",None,record=False,
            generator_version=state["state"]["generator_version"])
        if report["attempts"] != len(proposals):
            raise ValueError("Incomplete QuantLab mining chunk")
        for proposal in proposals:
            candidate = proposal["candidate"]
            mining.add(candidate.tree if candidate else None)
    candidates = mining.pool.candidates
    obs = mining.evaluator.observation(candidates,config["upper"]["max_members"])
    with torch.no_grad():
        _, chosen, _, _ = select_members(selector,obs,mining.evaluator,candidates,segment="validation",
                                         deterministic=True,contribution_ids=())
    return mining, dict(model="frozen previously trained QuantLab", training_attempts=None,
                        checkpoint=str(parent), checkpoint_sha256=file_hash(parent),
                        selected_ids=[candidates[i].tree.id for i in chosen],
                        generator_version=state["state"]["generator_version"],selector_version=state["state"]["selector_version"])


def run(args):
    directory = args.output_root / args.pool / args.method
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"report.json").exists():
        return
    if (directory/"attempts.jsonl").exists():
        (directory/"attempts.jsonl").replace(directory/"previous_attempts.jsonl")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    if args.method != "random":
        torch.cuda.set_per_process_memory_fraction(.15)
    protocol = json.loads((ANNUAL/args.pool/"hours_48/protocol/protocol.json").read_text(encoding="utf-8"))
    config = deepcopy(protocol["config"])
    config.update(torch_threads=1, signal_cache_size=24)
    grammar = Grammar(**config["grammar"])
    initial = [grammar.validate(Node.from_dict(json.loads(line)["ast"]))
               for line in Path(config["initial_library"]).read_text(encoding="utf-8").splitlines()]
    known = {tree.id for tree in initial}
    task = protocol["annual_task"]
    tasks = config["tasks"] if args.all_windows else [config["tasks"][i] for i in TRAIN_WINDOWS]
    parent = Path(protocol["annual_long_train"]["parent_checkpoint"])
    external_method = "alphagen" if args.method == "alphagen_closed" else args.method
    save_json(directory/"protocol.json",dict(method=args.method, pool=args.pool, mining_budget=args.attempts,
        train_attempts_per_window=args.train_attempts, training_windows=[t["name"] for t in tasks],
        task=task, upstream_commit=COMMITS.get(external_method), fields=list(grammar.fields),
        thresholds=CHECK_THRESHOLDS, gpu_fraction=.15 if args.method!="random" else 0.,
        exclusion="initial library formulas excluded equally from novel discoveries"))
    save_json(directory/"progress.json",dict(phase="training" if external_method in COMMITS else "mining",attempts=0,budget=args.attempts))
    start=perf_counter()
    if external_method == "alphagen":
        mining, metadata=train_alphagen(grammar,config,tasks,task,directory,args.attempts,args.train_attempts,known,
                                        closed=args.method=="alphagen_closed")
    elif external_method == "alphaforge":
        mining, metadata=train_alphaforge(grammar,config,tasks,task,directory,args.attempts,args.train_attempts,known)
    else:
        mining, metadata=mine_local(args.method,grammar,config,task,directory,args.attempts,initial,parent)
    assert mining.attempts==args.attempts
    discoveries=mining.pool.discoveries
    stats=dict(attempts=mining.attempts, valid_syntax=mining.valid, existing_library=mining.existing,
               eligible_attempts=mining.eligible, g_qualified=len(discoveries), mining_seconds=perf_counter()-mining.started)
    save_json(directory/"locked_factors.json",[{"id":c.tree.id,"formula":c.tree.text(),"direction":c.direction,
                                              "search_metrics":c.search_metrics} for c in discoveries])
    save_torch(directory/"locked_candidates.pt",discoveries)
    del mining
    gc.collect()
    if args.method!="random":
        torch.cuda.empty_cache()
    annual=evaluator_for(task,grammar,config,feedback=True)
    feedback=annual.panels["feedback"]
    if len(feedback.dates)!=protocol["dates"]["validation_signal_days"] or not (feedback.membership.sum(1)==int(args.pool[-3:])).all():
        raise ValueError("Annual membership or calendar differs from the shared protocol")
    factors=[]
    for candidate in discoveries:
        passed, metrics=check_marks(annual,candidate)
        factors.append(dict(id=candidate.tree.id, formula=candidate.tree.text(),direction=candidate.direction,
                            passed=passed,metrics=metrics,monthly_ic=monthly_ic(annual,candidate)))
    report=dict(pool=args.pool,method=args.method,**stats,**metadata,heldout=task["feedback"],
                annual_passed=sum(f["passed"] for f in factors),factors=factors,thresholds=CHECK_THRESHOLDS,
                annual_signal_days=len(annual.panels["feedback"].dates),total_seconds=perf_counter()-start,
                peak_gpu_mib=torch.cuda.max_memory_reserved()/1024**2 if args.method!="random" else 0.)
    save_json(directory/"report.json",report)
    save_json(directory/"progress.json",dict(phase="complete",**stats,annual_passed=report["annual_passed"]))
    print("COMPLETE",args.pool,args.method,stats,"annual passed",report["annual_passed"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("pool",choices=("csi300","csi500"))
    parser.add_argument("method",choices=METHODS)
    parser.add_argument("--attempts",type=int,default=256)
    parser.add_argument("--train-attempts",type=int,default=128)
    parser.add_argument("--output-root",type=Path,default=OUTPUT)
    parser.add_argument("--all-windows",action="store_true")
    run(parser.parse_args())
