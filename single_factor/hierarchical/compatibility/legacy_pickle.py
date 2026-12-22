"""Resolve historical pickle references without registering global import aliases.

Used only for trusted checkpoints already loaded with weights_only=False.
The mapping preserves object names, never protocol or checkpoint identities.
"""
import pickle
from pickle import load

# Legacy top-level module path -> current subpackage path. Order is irrelevant;
# keys are the fully qualified names stored in old pickles.
CORE_MODULES = {
    "single_factor.hierarchical.ast": "single_factor.hierarchical.expressions.ast",
    "single_factor.hierarchical.bridge": "single_factor.hierarchical.runtime.bridge",
    "single_factor.hierarchical.comparison_data": "single_factor.hierarchical.comparison.data",
    "single_factor.hierarchical.comparison_generators": "single_factor.hierarchical.comparison.generators",
    "single_factor.hierarchical.comparison_legacy": "single_factor.hierarchical.comparison.legacy",
    "single_factor.hierarchical.comparison_metrics": "single_factor.hierarchical.evaluation.metrics",
    "single_factor.hierarchical.comparison_resume": "single_factor.hierarchical.comparison.resume",
    "single_factor.hierarchical.comparison_selectors": "single_factor.hierarchical.comparison.selectors",
    "single_factor.hierarchical.comparison_study": "single_factor.hierarchical.comparison.study",
    "single_factor.hierarchical.comparison_training": "single_factor.hierarchical.comparison.training",
    "single_factor.hierarchical.evaluation": "single_factor.hierarchical.generation.evaluation",
    "single_factor.hierarchical.experiments": "single_factor.hierarchical.runtime.experiments",
    "single_factor.hierarchical.io": "single_factor.hierarchical.runtime.io",
    "single_factor.hierarchical.models": "single_factor.hierarchical.generation.models",
    "single_factor.hierarchical.parallel": "single_factor.hierarchical.runtime.parallel",
    "single_factor.hierarchical.ppo": "single_factor.hierarchical.learning.ppo",
    "single_factor.hierarchical.rpn": "single_factor.hierarchical.expressions.rpn",
    "single_factor.hierarchical.search": "single_factor.hierarchical.generation.search",
    "single_factor.hierarchical.selection_bridge": "single_factor.hierarchical.selection.bridge",
    "single_factor.hierarchical.selection_config": "single_factor.hierarchical.selection.config",
    "single_factor.hierarchical.selection_evaluation": "single_factor.hierarchical.selection.evaluation",
    "single_factor.hierarchical.selection_models": "single_factor.hierarchical.selection.models",
    "single_factor.hierarchical.selection_search": "single_factor.hierarchical.selection.search",
    "single_factor.hierarchical.selection_training": "single_factor.hierarchical.selection.training",
    "single_factor.hierarchical.training": "single_factor.hierarchical.generation.training",
    "single_factor.hierarchical.verify": "single_factor.hierarchical.runtime.verify"
}
# Experiments used to be stored as top-level `experiments.dual_ppo.*` modules
# or bare script module names. Map the historical names to the new layout.
EXPERIMENT_MODULES = {
    "adaptive_bank_study": "experiments.dual_ppo.lower.adaptive_bank_study",
    "adaptive_history_continuation": "experiments.dual_ppo.lower.adaptive_history_continuation",
    "annual_long_supervisor": "experiments.dual_ppo.launch.annual_long_supervisor",
    "annual_long_train": "experiments.dual_ppo.annual_long_train",
    "audit_ic_only_learning": "experiments.dual_ppo.diagnostics.audit_ic_only_learning",
    "calibrated_dual_per_pool_study": "experiments.dual_ppo.joint.calibrated_dual_per_pool_study",
    "check_continuation_scale": "experiments.dual_ppo.diagnostics.check_continuation_scale",
    "check_factor_search": "experiments.dual_ppo.diagnostics.check_factor_search",
    "check_ic_objective": "experiments.dual_ppo.diagnostics.check_ic_objective",
    "check_ppo_design": "experiments.dual_ppo.diagnostics.check_ppo_design",
    "check_upper_ppo_design": "experiments.dual_ppo.diagnostics.check_upper_ppo_design",
    "count_aware_study": "experiments.dual_ppo.joint.count_aware_study",
    "count_rule_validation": "experiments.dual_ppo.diagnostics.count_rule_validation",
    "factor_search_policy": "experiments.dual_ppo.lower.factor_search_policy",
    "full_coverage_quote_inputs": "experiments.dual_ppo.coverage_studies.full_coverage_quote_inputs",
    "generate_edit_suggestions": "experiments.dual_ppo.language.generate_edit_suggestions",
    "generate_language_guidance": "experiments.dual_ppo.language.generate_language_guidance",
    "github_baseline_comparison": "experiments.dual_ppo.baselines.github_baseline_comparison",
    "history_panel": "experiments.dual_ppo.data.history_panel",
    "history_run": "experiments.dual_ppo.history_run",
    "ic_only_per_pool_study": "experiments.dual_ppo.joint.ic_only_per_pool_study",
    "improved_dual_per_pool_study": "experiments.dual_ppo.joint.improved_dual_per_pool_study",
    "language_guidance": "experiments.dual_ppo.language.language_guidance",
    "language_guidance_study": "experiments.dual_ppo.language_guidance_study",
    "language_guided_train": "experiments.dual_ppo.language_guided_train",
    "language_schema_study": "experiments.dual_ppo.language.language_schema_study",
    "launch_per_pool_research": "experiments.dual_ppo.launch.launch_per_pool_research",
    "long_factor_validation": "experiments.dual_ppo.evaluation.long_factor_validation",
    "market_study": "experiments.dual_ppo.market_study",
    "mine_adaptive_history": "experiments.dual_ppo.lower.mine_adaptive_history",
    "mine_models": "experiments.dual_ppo.lower.mine_models",
    "per_pool_research_study": "experiments.dual_ppo.joint.per_pool_research_study",
    "portfolio_attribution_trial": "experiments.dual_ppo.evaluation.portfolio_attribution_trial",
    "ppo_causal_backtest": "experiments.dual_ppo.evaluation.ppo_causal_backtest",
    "ppo_causal_diagnosis": "experiments.dual_ppo.evaluation.ppo_causal_diagnosis",
    "ppo_relative_portfolio_ranker": "experiments.dual_ppo.evaluation.ppo_relative_portfolio_ranker",
    "progressive_lower_study": "experiments.dual_ppo.lower.progressive_lower_study",
    "redesign_experiment": "experiments.dual_ppo.redesign_experiment",
    "redesign_objective": "experiments.dual_ppo.joint.redesign_objective",
    "redesign_supervisor": "experiments.dual_ppo.launch.redesign_supervisor",
    "refine_continuation_scale": "experiments.dual_ppo.diagnostics.refine_continuation_scale",
    "run_selected_dual": "experiments.dual_ppo.run_selected_dual",
    "stabilized_per_pool_study": "experiments.dual_ppo.joint.stabilized_per_pool_study",
    "strict_coverage_cadence": "experiments.dual_ppo.coverage_studies.strict_coverage_cadence",
    "strict_coverage_model_review": "experiments.dual_ppo.coverage_studies.strict_coverage_model_review",
    "strict_coverage_reward_ablation": "experiments.dual_ppo.coverage_studies.strict_coverage_reward_ablation",
    "strict_coverage_study": "experiments.dual_ppo.coverage_studies.strict_coverage_study",
    "subexpression_editor": "experiments.dual_ppo.lower.subexpression_editor",
    "subexpression_study": "experiments.dual_ppo.lower.subexpression_study",
    "summarize_github_baselines": "experiments.dual_ppo.baselines.summarize_github_baselines",
    "targeted_edit_study": "experiments.dual_ppo.lower.targeted_edit_study",
    "test_language_guidance": "experiments.dual_ppo.tests.test_language_guidance",
    "test_redesign_objective": "experiments.dual_ppo.tests.test_redesign_objective",
    "topn_factor_review": "experiments.dual_ppo.evaluation.topn_factor_review",
    "train_continuation_budget_trial": "experiments.dual_ppo.joint.train_continuation_budget_trial",
    "upper_active_weight_trial": "experiments.dual_ppo.upper.portfolio.upper_active_weight_trial",
    "upper_basis_invariant": "experiments.dual_ppo.upper.data.upper_basis_invariant",
    "upper_bridge_ablation": "experiments.dual_ppo.upper.data.upper_bridge_ablation",
    "upper_cadence_trial": "experiments.dual_ppo.upper.execution.upper_cadence_trial",
    "upper_cardinality_report": "experiments.dual_ppo.upper.count.upper_cardinality_report",
    "upper_cardinality_trial": "experiments.dual_ppo.upper.count.upper_cardinality_trial",
    "upper_checkpoint_gate": "experiments.dual_ppo.upper.policy.upper_checkpoint_gate",
    "upper_contextual_count_trial": "experiments.dual_ppo.upper.count.upper_contextual_count_trial",
    "upper_count_prior_trial": "experiments.dual_ppo.upper.count.upper_count_prior_trial",
    "upper_cross_window_size": "experiments.dual_ppo.upper.count.upper_cross_window_size",
    "upper_execution_ablation": "experiments.dual_ppo.upper.execution.upper_execution_ablation",
    "upper_factor_weight_trial": "experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial",
    "upper_financial_ttm": "experiments.dual_ppo.upper.data.upper_financial_ttm",
    "upper_formula_ppo_trial": "experiments.dual_ppo.upper.policy.upper_formula_ppo_trial",
    "upper_fresh_financial_trial": "experiments.dual_ppo.upper.data.upper_fresh_financial_trial",
    "upper_full_information_trial": "experiments.dual_ppo.upper.policy.upper_full_information_trial",
    "upper_group_prior_trial": "experiments.dual_ppo.upper.policy.upper_group_prior_trial",
    "upper_horizon_trial": "experiments.dual_ppo.upper.execution.upper_horizon_trial",
    "upper_marginal_credit_trial": "experiments.dual_ppo.upper.policy.upper_marginal_credit_trial",
    "upper_menu_coverage": "experiments.dual_ppo.upper.diagnostics.upper_menu_coverage",
    "upper_monthly_books": "experiments.dual_ppo.upper.rolling.upper_monthly_books",
    "upper_monthly_formula_trial": "experiments.dual_ppo.upper.rolling.upper_monthly_formula_trial",
    "upper_monthly_policy": "experiments.dual_ppo.upper.rolling.upper_monthly_policy",
    "upper_online_mixture": "experiments.dual_ppo.upper.rolling.upper_online_mixture",
    "upper_panel_bridge": "experiments.dual_ppo.upper.data.upper_panel_bridge",
    "upper_pool_gate_trial": "experiments.dual_ppo.upper.rolling.upper_pool_gate_trial",
    "upper_posterior_trial": "experiments.dual_ppo.upper.policy.upper_posterior_trial",
    "upper_refresh_observation_trial": "experiments.dual_ppo.upper.rolling.upper_refresh_observation_trial",
    "upper_regime_portfolio": "experiments.dual_ppo.upper.portfolio.upper_regime_portfolio",
    "upper_residual_ppo_trial": "experiments.dual_ppo.upper.policy.upper_residual_ppo_trial",
    "upper_rolling_books": "experiments.dual_ppo.upper.rolling.upper_rolling_books",
    "upper_rolling_report": "experiments.dual_ppo.upper.rolling.upper_rolling_report",
    "upper_rolling_selector": "experiments.dual_ppo.upper.rolling.upper_rolling_selector",
    "upper_scale_study": "experiments.dual_ppo.upper.count.upper_scale_study",
    "upper_sequential_ppo_trial": "experiments.dual_ppo.upper.policy.upper_sequential_ppo_trial",
    "upper_soft_top50_trial": "experiments.dual_ppo.upper.portfolio.upper_soft_top50_trial",
    "upper_split_credit_trial": "experiments.dual_ppo.upper.policy.upper_split_credit_trial",
    "upper_stock_ranker": "experiments.dual_ppo.upper.portfolio.upper_stock_ranker",
    "upper_swap_study": "experiments.dual_ppo.upper.policy.upper_swap_study",
    "upper_unscreened_bank_trial": "experiments.dual_ppo.upper.diagnostics.upper_unscreened_bank_trial",
    "upper_valuation_bridge": "experiments.dual_ppo.upper.data.upper_valuation_bridge",
    "walk_forward_factor_backtest": "experiments.dual_ppo.evaluation.walk_forward_factor_backtest",
    "walk_forward_lower_reward": "experiments.dual_ppo.evaluation.walk_forward_lower_reward",
    "walk_forward_selector_trial": "experiments.dual_ppo.evaluation.walk_forward_selector_trial",
    "walk_forward_summary": "experiments.dual_ppo.evaluation.walk_forward_summary"
}


class Unpickler(pickle.Unpickler):
    """Translate historical module paths only while resolving classes in a trusted checkpoint."""

    def find_class(self, module, name):
        if module in CORE_MODULES:
            module = CORE_MODULES[module]
        else:
            # Bare script names (e.g. "upper_swap_study") and old package-qualified
            # experiment names both resolve through the same lookup table.
            old_name = module.removeprefix("experiments.dual_ppo.")
            module = EXPERIMENT_MODULES.get(old_name, module)
        # Do not register aliases in sys.modules; only remap this unpickler's lookup.
        return super().find_class(module, name)
