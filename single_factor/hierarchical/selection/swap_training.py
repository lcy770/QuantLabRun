"""Exact replacement credit for equal-weight portfolio selection."""
from random import Random

import numpy as np

from ..comparison.training import seed_number
from ..learning.ppo import complete_returns, gae_targets
from .evaluation import member_deficiency


EPISODES = 16


class ExactSwapScores:
    """Compute all equal-weight replacement utilities from daily cross-sectional Gram matrices."""
    def __init__(self, evaluator, candidates):
        scoring = evaluator.panels["feedback"]
        signals = np.stack([evaluator.segment(c.tree,"feedback")[1]*c.direction for c in candidates], axis=-1)
        # Center each factor within the valid cross-section so the Gram matrix gives covariances.
        centered = np.where(scoring.mask[...,None], signals, 0.)
        centered = np.where(scoring.mask[...,None], centered-centered.sum(axis=1)[:,None,:]/scoring.count[:,None,None],0.)
        # Precompute factor covariance and factor-return covariance per day, avoiding O(n^3) rescoring.
        self.gram = np.einsum("dni,dnj->dij",centered,centered,optimize=True)/scoring.count[:,None,None]
        self.cross = np.einsum("dni,dn->di",centered,scoring.y,optimize=True)/scoring.count[:,None]
        self.active = scoring.active
        self.deficiency = np.array([member_deficiency(evaluator.directed_metrics(c.tree,"feedback",c.direction),
                                                       evaluator.thresholds) for c in candidates])
        self.settings = evaluator.config["reward"]
        if self.settings.get("portfolio_weight") or self.settings["member_segment"] != "feedback":
            raise ValueError("Exact swap rewards require the existing statistical objective")

    def utility(self, variance, cross, deficiency):
        # Daily IC of an equal-weight group: covariance over group volatility, clipped per day.
        daily = np.divide(cross,np.sqrt(np.maximum(variance,0.)),out=np.zeros_like(cross),
                          where=(variance>1e-20)&self.active)
        daily = np.clip(daily,-1.,1.)
        blocks = np.stack([daily[...,start:start+self.settings["block_days"]].mean(-1)
                           for start in range(0,len(self.active),self.settings["block_days"])],axis=-1)
        return self.settings["alpha"]*daily.mean(-1)-self.settings["beta"]*blocks.std(-1)-self.settings["gamma"]*deficiency

    def credits(self, selected):
        """Score every one-for-one member swap using rank-one updates of the group statistics."""
        group = np.array(selected,dtype=int)
        rest = np.array([i for i in range(len(self.deficiency)) if i not in selected],dtype=int)
        row_sums = self.gram[:,:,group].sum(-1)
        base_variance = row_sums[:,group].sum(-1)
        base_cross = self.cross[:,group].sum(-1)
        base_deficiency_sum = self.deficiency[group].sum()
        base = float(self.utility(base_variance,base_cross,base_deficiency_sum/len(group)))
        if not len(rest):
            return base,{int(i):0. for i in group}
        diagonal=np.diagonal(self.gram,axis1=1,axis2=2)
        # Remove one selected member and add one alternative, reusing summed covariances.
        variance = (base_variance[:,None,None] - 2.*row_sums[:,group,None]
                    + diagonal[:,group,None] + 2.*row_sums[:,None,rest]
                    - 2.*self.gram[:,group[:,None],rest] + diagonal[:,None,rest])
        cross = base_cross[:,None,None] - self.cross[:,group,None] + self.cross[:,None,rest]
        deficit = (base_deficiency_sum-self.deficiency[group,None]+self.deficiency[None,rest])/len(group)
        utilities = self.utility(variance.transpose(1,2,0),cross.transpose(1,2,0),deficit)
        # Each member gets the mean utility gain over all possible replacements.
        return base,dict(zip(map(int,group),map(float,base-utilities.mean(axis=1)),strict=True))


def train_window(selector, evaluator, candidates, name, mode, *, encode, draw, score_factory=ExactSwapScores, return_rollouts=False):
    """Train the upper selector for one task window using terminal or exact-swap credit."""
    observation = evaluator.observation(candidates,evaluator.config["upper"]["max_members"])
    count = observation.maximum
    if not candidates:
        raise ValueError("Missing candidate pool")
    encodings=encode(selector.policy,observation)
    device=next(selector.policy.parameters()).device
    swaps=score_factory(evaluator,candidates) if mode=="swap" else None
    histories, values, differences, ics = [], [], [], []
    combinations = set()
    for i in range(EPISODES):
        group, trace = draw(selector.policy,observation,count,encodings,device,
                           seed_number("upper_swap_train",name,i),record=True)
        score=evaluator.utility(candidates,group,"feedback")
        value=score["utility"]
        ics.append(score["ic"])
        combinations.add(group)
        trace[-1]["reward"]=value
        complete_returns(trace)
        gae_targets(trace,1.)
        if swaps is not None:
            # The swap mode keeps the same terminal return but replaces each member's
            # advantage with its exact marginal replacement credit.
            exact, credits=swaps.credits(group)
            differences.append(abs(exact-value))
            if differences[-1]>2e-7:
                raise ValueError("Exact swap score does not match the production reward")
            for row in trace:
                row["advantage"]=credits[row["index"]]
        histories.append(trace)
        values.append(value)
    result=selector.learn(histories,Random(seed_number("upper_swap_update",name)))
    metrics = dict(count=count,episodes=EPISODES,mean_reward=float(np.mean(values)),
                   mean_ic=float(np.mean(ics)),unique_combinations=len(combinations),
                   alternatives_per_member=len(candidates)-count,max_reward_error=max(differences,default=0.),**result)
    return (metrics, histories) if return_rollouts else metrics
