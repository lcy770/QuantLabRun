"""Evaluate persistent member quality over successive feedback windows."""
from functools import lru_cache

import numpy as np
import torch

from single_factor._vendor.alphagen.utils.correlation import batch_spearmanr
from .evaluation import SelectionEvaluator, member_deficiency
from .swap_training import ExactSwapScores


def feedback_blocks(evaluator, tree, direction):
    """Split the feedback period into fixed 20-day blocks and score each block separately."""
    raw, _, daily, _ = evaluator.segment(tree,"feedback")
    panel = evaluator.panels["feedback"]
    valid = np.isfinite(raw) & panel.mask
    ranks = batch_spearmanr(torch.from_numpy(np.where(valid,raw,np.nan)),torch.from_numpy(np.where(valid,panel.target,np.nan))).numpy()
    blocks=[]
    for first in range(0,len(daily),20):
        end=min(first+20,len(daily)); selected=np.isfinite(daily[first:end])
        ic=daily[first:end][selected]*direction; ric=ranks[first:end][selected]*direction
        deviation=float(ic.std()) if len(ic) else 0.
        # Coverage is measured against the days with valid cross-sectional targets in this block.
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
        # Block scores are deterministic for a fixed tree and direction, so cache them across candidates.
        self.block_metrics=lru_cache(maxsize=4096)(lambda tree,direction:feedback_blocks(self,tree,direction))

    def persistent_deficiency(self,candidate):
        """Penalize both average weakness and the worst feedback block."""
        values=[member_deficiency(m,self.thresholds) for m in self.block_metrics(candidate.tree,candidate.direction)]
        return .5*float(np.mean(values))+.5*max(values) if values else 1.

    def utility(self,candidates,indices,segment="feedback",weights=None):
        result=super().utility(candidates,indices,segment,weights)
        if segment=="feedback" and indices:
            # Replace the instantaneous quality penalty with the persistence-aware penalty.
            deficiency=float(np.mean([self.persistent_deficiency(candidates[i]) for i in indices]))
            penalty=self.config["reward"]["gamma"]*deficiency
            result["utility"]+=result["quality_penalty"]-penalty
            result.update(deficiency=deficiency,quality_penalty=penalty)
        return result


class PersistentSwapScores(ExactSwapScores):
    """Exact swap scores using the same persistence penalty as PersistentEvaluator."""

    def __init__(self,evaluator,candidates):
        super().__init__(evaluator,candidates)
        # Replace per-candidate deficiencies so swap credits match the persistent objective.
        self.deficiency=np.asarray([evaluator.persistent_deficiency(c) for c in candidates])
