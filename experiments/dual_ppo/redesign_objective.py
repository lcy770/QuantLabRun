"""Correct lower-stage reward, bounded factor discovery, and independent PPO critics."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import lru_cache
from math import fsum
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adaptive_bank_study import AdaptiveStartBank, ExpandedStarter, DEFAULT_CAPACITY, DEFAULT_LOW_USAGE_RATE, DEFAULT_MINIMUM_EXPOSURES
from annual_long_train import LongGenerator, selector_for
from train_continuation_budget_trial import EDIT_COST, FIXED_DRAWS, MAX_EDITS, CRITIC_ROLLOUTS, critic_rows, endpoint_target
from single_factor.hierarchical.comparison_training import seed_number
from single_factor.hierarchical.io import check_budget
from single_factor.hierarchical.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection_evaluation import ContinuationQuality, SelectionEvaluator, quality_score, member_deficiency
from single_factor.hierarchical.selection_search import CandidatePool, collect_proposal
from single_factor._vendor.alphagen.utils.correlation import batch_spearmanr
from upper_swap_study import ExactSwapScores


ARMS = ("current", "reward", "critic", "persistence")


def terminal_utility(quality, duplicate, persistence=None):
    """Preserve the final quality scale and remove positive discovery credit for repeats."""
    value = quality if persistence is None else .5 * quality + .5 * persistence
    # A repeat is worth at most an invalid discovery. This prevents a safe zero
    # reward from becoming an attractive alternative to exploring novel factors.
    return min(-1., value) if duplicate else value


def terminal_correction(quality, terminal):
    """Potential shaping telescopes to terminal utility minus initial quality."""
    return terminal - quality


class DiscoveryBank(AdaptiveStartBank):
    """Use the existing date-aware bounded bank and retain every attempted identity."""

    def __init__(self, initial, pool, search_start, maturity, limit=200):
        super().__init__(initial, pool, search_start, maturity, limit)
        self.initial_ids = frozenset(self.entries)
        self.seen_ids = set()
        self.seen_signals = set()
        self.start_quality = {}

    def observe(self, evaluator, limit, remaining=1.):
        observation = super().observe(evaluator, limit, remaining)
        stats = tuple((self.start_quality.get(identity, 0.), *row[1:])
                      for identity, row in zip(observation.ids, observation.statistics, strict=True))
        return replace(observation, statistics=stats)

    def record_source(self, source, evaluator):
        if source is None or source in self.start_quality:
            return
        entry = self.entries.get(source)
        tree = entry["tree"] if entry else next((c.tree for c, _ in self.active if c.tree.id == source), None)
        if tree is not None:
            candidate, _ = evaluator.assess(tree, "source_quality")
            self.start_quality[source] = candidate.quality
            self.seen_signals.add(candidate.signal_hash)

    def duplicate(self, candidate):
        return bool(candidate is not None and (candidate.tree.id in self.initial_ids or
                    candidate.tree.id in self.seen_ids or candidate.signal_hash in self.seen_signals))

    def add_seen(self, candidate):
        if candidate is not None:
            self.seen_ids.add(candidate.tree.id)
            self.seen_signals.add(candidate.signal_hash)

    def refresh_from(self, banks):
        self.refresh(banks, 730, DEFAULT_MINIMUM_EXPOSURES, DEFAULT_CAPACITY, DEFAULT_LOW_USAGE_RATE)
        self.seen_ids.update(c.tree.id for c,_ in self.active)

    def commit(self, proposals):
        # Usage protection and per-seed success statistics refer to genuinely new factors.
        super().commit([{**p,"eligible":bool(p["accepted"])} for p in proposals])


def collect_novel(generator, evaluator, bank, config, rng, task, count, tag, background=(), record=False):
    """Keep attempt, initial-gate and genuinely new discoveries separate."""
    pool = CandidatePool(config["search"]["candidate_capacity"], background)
    for candidate in background:
        bank.add_seen(candidate)
    proposals = []
    started = perf_counter()
    for offset in range(0, count, config["lower"]["batch_formulas"]):
        check_budget()
        size = min(config["lower"]["batch_formulas"], count-offset)
        observation = bank.observe(evaluator, None, (count-offset)/count)
        committed = []
        for i in range(size):
            proposal = collect_proposal(generator, evaluator, observation, config["lower"], rng.randrange(2**31),
                                        f"{tag}_{offset+i}", record)
            bank.record_source(proposal["source_id"], evaluator)
            candidate = proposal["candidate"]
            eligible = proposal["eligible"]
            # The frozen identities are also used for counterfactual STOP and calibration rewards.
            if record:
                proposal["novelty_ids"] = frozenset(bank.seen_ids)
                proposal["novelty_signals"] = frozenset(bank.seen_signals)
                proposal["initial_ids"] = bank.initial_ids
            repeated = bank.duplicate(candidate)
            proposal["eligible"] = eligible and not repeated
            pool.add(proposal)
            proposal["eligible"] = eligible
            proposal["duplicate"] = repeated or proposal["duplicate"]
            proposal["credited"] = True
            proposal["base_reward"] = terminal_utility(candidate.quality if candidate else -1., proposal["duplicate"])
            bank.add_seen(candidate)
            committed.append(proposal)
            proposals.append(proposal)
        bank.commit(committed)
    return pool, proposals, dict(attempts=len(proposals), new_factors=len(pool.discoveries)-len(background),
                                 duplicate_count=sum(p["duplicate"] for p in proposals),
                                 eligible_count=sum(p["eligible"] for p in proposals),
                                 candidate_count=len(pool.candidates), wall_seconds=perf_counter()-started)


def feedback_blocks(evaluator, tree, direction):
    raw, _, daily, _ = evaluator.segment(tree,"feedback")
    panel = evaluator.panels["feedback"]
    valid = np.isfinite(raw) & panel.mask
    ranks = batch_spearmanr(torch.from_numpy(np.where(valid,raw,np.nan)),torch.from_numpy(np.where(valid,panel.target,np.nan))).numpy()
    blocks=[]
    for first in range(0,len(daily),20):
        end=min(first+20,len(daily)); selected=np.isfinite(daily[first:end])
        ic=daily[first:end][selected]*direction; ric=ranks[first:end][selected]*direction
        deviation=float(ic.std()) if len(ic) else 0.
        blocks.append(dict(ic=float(ic.mean()) if len(ic) else np.nan,
                           rank_ic=float(np.mean(ric[np.isfinite(ric)])) if np.isfinite(ric).any() else np.nan,
                           icir=float(ic.mean()/deviation) if deviation>0 else np.nan,
                           coverage=float(valid[first:end].sum()/max(1,panel.mask[first:end].sum())),
                           invalid_values=bool(np.isinf(raw[first:end]).any())))
    return blocks


class PersistentEvaluator(SelectionEvaluator):
    """Apply the same member persistence penalty to the true and exact-swap objectives."""
    def __init__(self,grammar,panels,config):
        super().__init__(grammar,panels,config)
        self.block_metrics=lru_cache(maxsize=4096)(lambda tree,direction:feedback_blocks(self,tree,direction))

    def persistent_deficiency(self,candidate):
        values=[member_deficiency(m,self.thresholds) for m in self.block_metrics(candidate.tree,candidate.direction)]
        return .5*float(np.mean(values))+.5*max(values) if values else 1.

    def utility(self,candidates,indices,segment="feedback",weights=None):
        result=super().utility(candidates,indices,segment,weights)
        if segment=="feedback" and indices:
            deficiency=float(np.mean([self.persistent_deficiency(candidates[i]) for i in indices]))
            penalty=self.config["reward"]["gamma"]*deficiency
            result["utility"]+=result["quality_penalty"]-penalty
            result.update(deficiency=deficiency,quality_penalty=penalty)
        return result


class PersistentSwapScores(ExactSwapScores):
    def __init__(self,evaluator,candidates):
        super().__init__(evaluator,candidates)
        self.deficiency=np.asarray([evaluator.persistent_deficiency(c) for c in candidates])


class Scores:
    """Cache actual F/G scores and the later three-block terminal score, never future actor inputs."""

    def __init__(self, evaluator, persistent):
        self.evaluator = evaluator
        self.persistent = persistent
        quality = ContinuationQuality(evaluator.grammar, {k:evaluator.panels[k] for k in ("fit","search")}, evaluator.config)
        self.quality = lru_cache(maxsize=32768)(quality.quality)
        self.persistence = lru_cache(maxsize=4096)(self._persistence)

    def _persistence(self, tree):
        evaluator = self.evaluator
        direction = evaluator.direction(tree)
        if not direction:
            return -1.
        metrics=evaluator.block_metrics(tree,direction) if isinstance(evaluator,PersistentEvaluator) else feedback_blocks(evaluator,tree,direction)
        blocks=[quality_score(m,evaluator.thresholds) for m in metrics]
        return .5 * float(np.mean(blocks)) + .5 * min(blocks) if blocks else -1.

    def terminal(self, tree, proposal):
        candidate, _ = self.evaluator.assess(tree, "continuation_terminal")
        duplicate = (tree.id in proposal["initial_ids"] or tree.id in proposal["novelty_ids"]
                     or candidate.signal_hash in proposal["novelty_signals"])
        return terminal_utility(candidate.quality, duplicate, self.persistence(tree) if self.persistent else None)


def critic_parameters(policy, upper):
    def is_critic(name):
        if upper:
            return name.startswith(("critic.","value_head."))
        return name.startswith(("starter.critic.","editor.critic_","editor.value_head."))
    actor, critic = [], []
    for name, parameter in policy.named_parameters():
        (critic if is_critic(name) else actor).append(parameter)
    if not actor or not critic or set(map(id,actor)) & set(map(id,critic)):
        raise ValueError("Actor and critic parameter ownership must be disjoint")
    return actor, critic


class SplitPPO:
    """Actor KL protection must never truncate the independent critic regression."""

    def __init__(self, policy, settings, *, upper=False):
        self.policy, self.settings = policy, settings
        self.actor_params, self.critic_params = critic_parameters(policy, upper)
        self.actor = torch.optim.Adam(self.actor_params, lr=settings["learning_rate"])
        self.critic = torch.optim.Adam(self.critic_params, lr=settings["learning_rate"])

    def checkpoint(self):
        return dict(actor_optimizer=self.actor.state_dict(),critic_optimizer=self.critic.state_dict())

    def restore(self,state):
        self.actor.load_state_dict(state["actor_optimizer"])
        self.critic.load_state_dict(state["critic_optimizer"])

    def learn(self, rows, rng, values):
        cfg=self.settings["ppo"]
        device=next(self.policy.parameters()).device
        advantage=np.asarray([r["advantage"] for r in rows],dtype=float)
        target=np.asarray([r["value_target"] for r in rows],dtype=float)
        old=np.asarray([r["logp"] for r in rows],dtype=float)
        prediction=np.asarray([r["value"] for r in rows],dtype=float)
        if not all(np.isfinite(x).all() for x in (advantage,target,old,prediction)):
            raise FloatingPointError("Non-finite PPO rollout")
        raw_std=float(advantage.std())
        if raw_std>1e-8:
            advantage=(advantage-advantage.mean())/raw_std
        batch_size=cfg["batch_size"]
        replay=self.policy.rows
        with torch.no_grad():
            actual=np.array([float(x[0]) for i in range(0,len(rows),batch_size) for x in replay(rows[i:i+batch_size])])
        error=float(np.max(abs(actual-old)))
        if not np.isfinite(error) or error>2e-5:
            scalar=getattr(self.policy,"replay_row",None) or self.policy.row
            replay=lambda batch: [scalar(r) for r in batch]
            with torch.no_grad():actual=np.array([float(replay([r])[0][0]) for r in rows])
            error=float(np.max(abs(actual-old)))
            if not np.isfinite(error) or error>2e-5:
                raise ValueError(f"Old policy probability mismatch {error}")
        actor_loss, entropy_log, kls, actor_norms, critic_losses, critic_norms = [],[],[],[],[],[]
        stopped=False
        for _ in range(cfg["epochs"]):
            order=list(range(len(rows)));rng.shuffle(order)
            for start in range(0,len(order),batch_size):
                indices=order[start:start+batch_size]
                evaluated=replay([rows[i] for i in indices])
                logp=torch.stack([x[0] for x in evaluated])
                entropy=torch.stack([x[2] for x in evaluated]).mean()
                delta=logp-torch.tensor(old[indices],dtype=torch.float32,device=device)
                ratio=delta.exp()
                kl=((ratio-1)-delta).mean()
                if cfg["target_kl"] and float(kl.detach())>1.5*cfg["target_kl"]:
                    stopped=True;break
                a=torch.tensor(advantage[indices],dtype=torch.float32,device=device)
                loss=-torch.minimum(ratio*a,ratio.clamp(1-cfg["clip"],1+cfg["clip"])*a).mean()
                objective=loss-cfg["entropy_weight"]*entropy
                self.actor.zero_grad(set_to_none=True);objective.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.actor_params,cfg["max_grad_norm"],error_if_nonfinite=True)
                self.actor.step()
                actor_loss.append(float(loss.detach()));entropy_log.append(float(entropy.detach()));kls.append(float(kl.detach()));actor_norms.append(float(norm))
            if stopped:break
        # Robust loss operates in a stable scale while the network predicts absolute terminal returns.
        scale=max(1.,float(target.std()))
        for _ in range(max(2,cfg["epochs"])):
            order=list(range(len(rows)));rng.shuffle(order)
            for start in range(0,len(order),batch_size):
                indices=order[start:start+batch_size]
                predicted=values([rows[i] for i in indices])
                truth=torch.tensor(target[indices],dtype=torch.float32,device=device)
                loss=F.smooth_l1_loss(predicted/scale,truth/scale)
                self.critic.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(self.critic_params,cfg["max_grad_norm"],error_if_nonfinite=True)
                self.critic.step();critic_losses.append(float(loss.detach()));critic_norms.append(float(norm))
        with torch.no_grad():
            after=torch.cat([values(rows[i:i+batch_size]).detach().cpu() for i in range(0,len(rows),batch_size)]).numpy()
        variance=float(np.var(target))
        return dict(actor_loss=float(np.mean(actor_loss)) if actor_loss else 0.,entropy=float(np.mean(entropy_log)) if entropy_log else 0.,
                    approx_kl=float(np.mean(kls)) if kls else 0.,value_loss=float(np.mean(critic_losses)),
                    value_mae_before=float(np.mean(abs(prediction-target))),value_mae_after=float(np.mean(abs(after-target))),
                    value_explained_variance=float(1-np.var(target-prediction)/variance) if variance>1e-12 else None,
                    actor_steps=len(actor_loss),critic_steps=len(critic_losses),optimizer_steps=len(actor_loss)+len(critic_losses),
                    kl_early_stop=stopped,old_logp_max_error=error,samples=len(rows),advantage_std_before_normalization=raw_std,
                    actor_gradient_norm=float(np.mean(actor_norms)) if actor_norms else 0.,critic_gradient_norm=float(np.mean(critic_norms)))


class RedesignedGenerator(LongGenerator):
    def __init__(self, grammar, config, initial, arm):
        super().__init__(grammar,config)
        self.arm=arm
        self.split = arm in ("critic","persistence")
        starter=ExpandedStarter(grammar,config["width"],tuple(t.id for t in initial),config["market_width"],
                                config["lower"]["start_exploration"],DEFAULT_CAPACITY).to(self.device)
        self.policy.starter=starter
        if self.split:
            editor=self.policy.editor
            editor.critic_numeric=nn.Sequential(nn.Linear(4,config["width"]),nn.Tanh(),nn.Linear(config["width"],1)).to(self.device)
            nn.init.zeros_(editor.critic_numeric[-1].weight);nn.init.zeros_(editor.critic_numeric[-1].bias)
            self.split_ppo=SplitPPO(self.policy,config["lower"])
        else:
            self.optimizer=torch.optim.Adam(self.policy.parameters(),lr=config["lower"]["learning_rate"])

    def warm_start(self, state):
        weights = state["policy"]
        if self.config["lower"].get("proposal_mode") == "language":
            # The new bank has different formula IDs. Old ID embeddings cannot
            # be assigned to unrelated formulas by their row numbers.
            weights = dict(weights)
            weights["starter.ids.weight"] = self.policy.starter.ids.weight.detach().clone()
            editor_init = self.config["lower"].get("language_editor_init")
            if editor_init:
                editor_weights = torch.load(editor_init, map_location="cpu", weights_only=True)
                expected = self.policy.editor.state_dict()
                if any(name not in expected or value.shape != expected[name].shape
                       for name, value in editor_weights.items()):
                    raise ValueError("Language denoising checkpoint is incompatible with the editor")
                weights.update({"editor." + name: value for name, value in editor_weights.items()})
        missing,extra=self.policy.load_state_dict(weights,strict=False)
        if extra or any(not n.startswith(("starter.discovered_encoder.","editor.critic_numeric.")) for n in missing):
            raise ValueError(f"Incompatible lower warm start: {missing}, {extra}")

    def checkpoint(self):
        if self.split:
            return dict(policy=self.policy.state_dict(),**self.split_ppo.checkpoint())
        return dict(policy=self.policy.state_dict(),optimizer=self.optimizer.state_dict())

    def restore(self,state):
        self.policy.load_state_dict(state["policy"])
        if self.split:self.split_ppo.restore(state)
        else:self.optimizer.load_state_dict(state["optimizer"])

    def states_value(self, states, features):
        editor=self.policy.editor
        value=editor.state_values([(tree,1,task) for tree,task in states])
        if self.split:
            value=value+editor.critic_numeric(torch.tensor(features,dtype=torch.float32,device=self.device)).flatten()
        return value

    def critic_values(self, rows):
        output=[None]*len(rows)
        edits=[];positions=[]
        for i,row in enumerate(rows):
            if row["kind"]=="start":
                obs=row["observation"]
                stats=torch.tensor(obs.statistics,dtype=torch.float32,device=self.device)
                context=stats.new_tensor((*obs.market,obs.remaining_fraction))
                output[i]=self.policy.starter.critic(torch.cat((context,stats.mean(0)))).squeeze()
            else:
                edits.append(row);positions.append(i)
        if edits:
            values=self.states_value([(r["tree"],r["task"]) for r in edits],[r["critic_features"] for r in edits])
            for i,v in zip(positions,values,strict=True):output[i]=v
        return torch.stack(output)

    def learn(self, proposals, rng, contributions=None, *, evaluator=None, reference_seconds=None):
        scores=Scores(evaluator,self.arm=="persistence")
        editor=self.policy.editor
        traces=[p["rows"][1:] for p in proposals]
        calibrated=critic_rows(traces,rng)
        if self.split:
            # More independent true endpoints, spread across different trajectories and remaining budgets.
            for i in rng.sample(list(range(len(traces))),len(traces)):
                if sum(map(len,calibrated.values()))>=4:break
                if traces[i] and i not in calibrated:calibrated[i]=(rng.randrange(len(traces[i])),)
        all_rows=[]; gains=[]; terminal_values=[]; calibration=[]; draw_count=0; unique_count=0
        for i,(proposal,trace) in enumerate(zip(proposals,traces,strict=True)):
            start=proposal["rows"][0]
            candidate=proposal["candidate"]
            if not trace or candidate is None:
                start["reward"]=-1.;complete_returns([start]);gae_targets([start],1.)
                all_rows.append(start);gains.append(-1.);terminal_values.append(-1.);continue
            task=trace[0]["task"]
            source_q=scores.quality(editor.as_node(trace[0]["tree"]))
            def features(state,remaining):
                node=editor.as_node(state)
                return (scores.quality(node),source_q,remaining/MAX_EDITS,float(node.id in proposal["novelty_ids"] or node.id in proposal["initial_ids"]))
            def endpoint(tree):return scores.terminal(tree,proposal)
            actual=terminal_utility(candidate.quality,proposal["duplicate"],scores.persistence(candidate.tree) if scores.persistent else None)
            edits=sum(r["action"] is not None for r in trace)
            credit=(float(np.tanh((contributions or {}).get(proposal["proposal_id"],{}).get("value",0.)))
                    if proposal.get("accepted") and not proposal["duplicate"] else 0.)
            with torch.no_grad():
                for j,row in enumerate(trace):row["critic_features"]=features(row["tree"],MAX_EDITS-j)
                old_values=self.states_value([(r["tree"],r["task"]) for r in trace],[r["critic_features"] for r in trace])
                for row,v in zip(trace,old_values.cpu().tolist(),strict=True):row["value"]=v
                for j,row in enumerate(trace):
                    before=scores.quality(editor.as_node(row["tree"]))
                    after=scores.quality(editor.as_node(row["after"]))
                    row["reward"]=after-before-EDIT_COST if row["action"] is not None else 0.
                    remaining=MAX_EDITS-j-1
                    if row["action"] is None:
                        advantage=actual-row["value"]
                    elif j==len(trace)-1 or remaining==0:
                        advantage=actual-EDIT_COST-row["value"]
                    else:
                        state=row["after"]
                        query=editor.task_embedding(task,editor.actor_encoder,editor.actor_task)
                        paths,locations,replacements,_=editor._sampling_distributions(state,1,query)
                        probabilities=locations.probs.double().cpu().tolist()
                        mass=fsum(probabilities[:-1]);stop=probabilities[-1]
                        successors=Counter()
                        if mass>0:
                            random=Random(seed_number(proposal["seed"],j,"successors"))
                            for k,n in Counter(random.choices(range(len(paths)),weights=probabilities[:-1],k=FIXED_DRAWS)).items():
                                actions,distribution=replacements(k)
                                for chosen in random.choices(range(len(actions)),weights=distribution.probs.cpu().tolist(),k=n):
                                    successors[editor.edit_kernel.apply(state,actions[chosen])]+=1
                            distinct=list(successors)
                            if remaining==1:
                                values=[endpoint(editor.as_node(t)) for t in distinct]
                            else:
                                numeric=[features(t,remaining-1) for t in distinct] if self.split else None
                                values=self.states_value([(t,task) for t in distinct],numeric).cpu().tolist()
                            expected=fsum(successors[t]*(v-EDIT_COST) for t,v in zip(distinct,values,strict=True))/FIXED_DRAWS
                            draw_count+=FIXED_DRAWS;unique_count+=len(distinct)
                        else:expected=0.
                        future=stop*endpoint(editor.as_node(state))+mass*expected
                        advantage=future-EDIT_COST-row["value"]
                    row["advantage"]=advantage+credit
                trace[-1]["reward"]+=terminal_correction(scores.quality(editor.as_node(trace[-1]["after"])),actual)
                complete_returns(trace)
                for j,row in enumerate(trace):row["value_target"]=row["return"]+row["critic_features"][0]
                for j in calibrated.get(i,()):
                    row=trace[j]
                    target=endpoint_target(editor,row,endpoint,0.,MAX_EDITS-j,CRITIC_ROLLOUTS,
                                           seed_number(proposal["seed"],j,"real_endpoint"))
                    calibration.append({**target,"prediction":row["value"],"single_path_target":row["value_target"]})
                    row["value_target"]=target["target"]
            # The start sees the absolute quality of the outcome; improvement only shapes the editor.
            start["reward"]=actual-EDIT_COST*edits+credit
            complete_returns([start]);gae_targets([start],1.)
            gains.append(candidate.quality-source_q);terminal_values.append(actual)
            all_rows.extend((start,*trace))
        result=(self.split_ppo.learn(all_rows,rng,self.critic_values) if self.split else
                update(self.policy,self.optimizer,all_rows,rng=rng,**self.config["lower"]["ppo"]))
        return dict(**result,attempts=len(proposals),mean_quality_improvement=float(np.mean(gains)),
                    mean_terminal_reward=float(np.mean(terminal_values)),mean_starter_reward=float(np.mean([p["rows"][0]["reward"] for p in proposals])),
                    mean_edit_count=float(np.mean([sum(r["action"] is not None for r in t) for t in traces])),
                    mean_edit_reward=float(np.mean([sum(r["reward"] for r in t) for t in traces])),
                    samples_per_state=FIXED_DRAWS,main_draws=draw_count,unique_successors=unique_count,
                    critic_calibration=calibration,critic_calibration_mae=float(np.mean([abs(r["target"]-r["prediction"]) for r in calibration])) if calibration else None)


def redesigned_selector(grammar, config, split):
    selector=selector_for("upper_ppo",grammar,config)
    if split:
        class IndependentSelector(type(selector)):
            def learn(self,rollouts,rng=None):
                rows=[r for trace in rollouts for r in trace]
                def values(batch):
                    return torch.stack([self.policy.value_head(self.policy.critic(r["observation"])[1]).squeeze() for r in batch])
                return self.split_ppo.learn(rows,rng or Random(0),values)
            def checkpoint(self):return dict(policy=self.policy.state_dict(),**self.split_ppo.checkpoint())
            def restore(self,state):
                self.policy.load_state_dict(state["policy"]);self.split_ppo.restore(state)
        selector.__class__=IndependentSelector
        selector.split_ppo=SplitPPO(selector.policy,config["upper"],upper=True)
    return selector
