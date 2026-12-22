"""Train a dual PPO with a bounded, date-aware starting-factor pool."""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from math import log1p
from pathlib import Path
import random
import shutil

import torch
from torch.distributions import Categorical

from experiments.dual_ppo.market_study import NODE
from single_factor.hierarchical.comparison import training as comparison_training
from single_factor.hierarchical.expressions.ast import Node
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.comparison.training import NodeRunner, seed_number
from single_factor.hierarchical.runtime.io import digest, save_json
from single_factor.hierarchical.generation.models import Observation, RPNEncoder
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.models import FullBankStarter
from single_factor.hierarchical.selection.search import StartBank, build_candidate_pool


DEFAULT_CAPACITY = 3200
DEFAULT_LOW_USAGE_RATE = 0.0002
# With five thousand eligible draws, a single observed draw reaches 0.02%.
DEFAULT_MINIMUM_EXPOSURES = 5000


class ExpandedStarter(FullBankStarter):
    """Reuse the stable seed embeddings and encode new formulas by content."""

    def __init__(self, grammar, width, seed_ids, market_width, exploration, active_capacity):
        self.seed_ids = tuple(seed_ids)
        self.seed_positions = {identity: position for position, identity in enumerate(self.seed_ids)}
        if not self.seed_ids or len(self.seed_positions) != len(self.seed_ids) or active_capacity < len(self.seed_ids):
            raise ValueError("Unique seed IDs and enough active capacity for the initial library are required")
        super().__init__(width, len(self.seed_ids), market_width, exploration)
        self.active_capacity = active_capacity
        self.discovered_encoder = RPNEncoder(grammar, width)

    def distribution(self, observation):
        if observation.ids == self.seed_ids:
            return super().distribution(observation)
        if not 0 < len(observation.ids) <= self.active_capacity or len(observation.trees) != len(observation.ids):
            raise ValueError("The active starting-factor count must stay within configured capacity")
        positions = [self.seed_positions.get(identity) for identity in observation.ids]
        original_count = sum(position is not None for position in positions)
        supplemental = observation.trees[original_count:]
        if any(position is None for position in positions[:original_count]) or any(
                position is not None for position in positions[original_count:]):
            raise ValueError("Active original seed IDs must precede any admitted formulas")
        reference = self.ids.weight
        active_positions = torch.tensor(positions[:original_count], dtype=torch.long, device=reference.device)
        embeddings = reference.index_select(0, active_positions)
        encoded = self.discovered_encoder.encode([], roots=supplemental)
        if supplemental:
            embeddings = torch.cat((embeddings, torch.stack([encoded[tree] for tree in supplemental])))
        stats = embeddings.new_tensor(observation.statistics)
        context = embeddings.new_tensor((*observation.market, observation.remaining_fraction))
        query = self.actor_context(context)
        logits = (embeddings + self.actor_stats(stats)) @ query / embeddings.shape[1] ** 0.5
        probabilities = (1 - self.exploration) * logits.softmax(0) + self.exploration / len(logits)
        value = self.critic(torch.cat((context, stats.mean(dim=0)))).squeeze()
        return Categorical(probs=probabilities), value


class AdaptiveStartBank(StartBank):
    """Replace rarely drawn starting factors with eligible recent discoveries."""

    def __init__(self, initial, pool, search_start, maturity, limit):
        super().__init__(initial)
        self.pool = pool
        self.search_start = search_start
        self.maturity = maturity
        self.limit = limit
        self.discoveries = ()
        self.active = ()
        self.supplemental_stats = {}
        self.retired_ids = ()
        self.total_draws = 0
        self.drawn = Counter()
        self.produced_qualified = set()
        self.unavailable_draws = Counter()
        self.admitted_exposures = Counter()
        self.prior_draws = 0
        self.roster_initialized = False
        self.suspended_since = {}
        self.pending_count = 0
        self.last_pruned = ()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "total_draws" not in state:
            saved = {**self.entries, **self.supplemental_stats}
            self.drawn = Counter({identity: row["attempts"] for identity, row in saved.items() if row["attempts"]})
            self.produced_qualified = {identity for identity, row in saved.items() if row["qualified"]}
            self.total_draws = self.drawn.total() + self.new["attempts"]
            self.unavailable_draws = Counter()
            self.admitted_exposures = Counter()
            self.prior_draws = 0
            self.retired_ids = ()
        if "roster_initialized" not in state:
            self.roster_initialized = False
            self.suspended_since = {}
            self.pending_count = 0
            self.last_pruned = ()
            self.retired_ids = ()
            self.active = ()

    def refresh(self, banks, recent_days, minimum_exposures, active_capacity, low_usage_rate):
        earliest = self.search_start - timedelta(days=recent_days)
        if active_capacity < len(self.entries):
            raise ValueError("Active capacity must hold the starting library")
        previous = sorted(
            (bank for bank in banks if bank.pool == self.pool and bank.maturity < self.search_start),
            key=lambda bank: (bank.maturity, bank.search_start), reverse=True,
        )
        recent = [bank for bank in previous if bank.maturity >= earliest]
        self.prior_draws = sum(bank.total_draws for bank in recent)
        drawn, unavailable, admitted_exposures = Counter(), Counter(), Counter()
        qualifying = set()
        for bank in recent:
            drawn.update(bank.drawn)
            unavailable.update(bank.unavailable_draws)
            admitted_exposures.update(bank.admitted_exposures)
            qualifying.update(bank.produced_qualified)

        if not self.roster_initialized:
            inherited = next((bank for bank in previous if bank.roster_initialized), None)
            if inherited is not None:
                self.retired_ids = inherited.retired_ids
                self.active = inherited.active
                self.suspended_since = inherited.suspended_since.copy()
            self.roster_initialized = True

        originals = set(self.entries).difference(self.retired_ids)
        admitted = {candidate.tree.id: (candidate, maturity) for candidate, maturity in self.active}
        waiting = {}
        for bank in previous:
            for candidate in bank.discoveries:
                identity = candidate.tree.id
                if (identity not in originals and identity not in admitted
                        and bank.maturity > self.suspended_since.get(identity, date.min)):
                    waiting.setdefault(identity, (candidate, bank.maturity))

        free = active_capacity - len(originals) - len(admitted)
        if free < 0:
            raise ValueError("Saved active factors exceed the current capacity")
        overflow = len(waiting) - free
        self.last_pruned = ()
        if overflow > 0:
            rates = {}
            for identity in (*originals, *admitted):
                exposures = (self.prior_draws - unavailable[identity] if identity in self.entries
                             else admitted_exposures[identity])
                if exposures >= minimum_exposures and identity not in qualifying:
                    usage = drawn[identity] / exposures
                    if usage <= low_usage_rate:
                        rates[identity] = (usage, exposures)
            # Choose the lowest actual usage rates, even if the number of
            # draws happens to be lower for another formula.
            eligible = sorted(rates, key=lambda identity: (rates[identity][0], -rates[identity][1], identity))
            removed = eligible[:min(overflow, self.limit)]
            self.last_pruned = tuple({"formula_id": identity, "usage_rate": rates[identity][0],
                                      "exposures": rates[identity][1]} for identity in removed)
            for identity in removed:
                originals.discard(identity)
                admitted.pop(identity, None)
                self.suspended_since[identity] = self.search_start
            free += len(removed)

        for identity, evidence in list(waiting.items())[:free]:
            if identity in self.entries:
                originals.add(identity)
            else:
                admitted[identity] = evidence
            self.suspended_since.pop(identity, None)
        self.pending_count = max(0, len(waiting) - free)
        self.retired_ids = tuple(identity for identity in self.entries if identity not in originals)
        self.active = tuple(admitted.values())
        self.supplemental_stats = {
            identity: self.supplemental_stats.get(identity, dict(attempts=0, reward_sum=0.0, qualified=0, duplicates=0))
            for identity in admitted
        }

    def observe(self, evaluator, limit, remaining=1.0):
        if limit is not None:
            raise ValueError("The adaptive bank defines its own active pool")
        retired = set(self.retired_ids)
        ids, trees, stats = [], [], []

        def append(tree, entry, quality, known):
            ids.append(tree.id)
            trees.append(tree)
            attempts = entry["attempts"]
            count = max(attempts, 1)
            stats.append((quality, log1p(attempts), entry["reward_sum"] / count, entry["qualified"] / count,
                          entry["duplicates"] / count, float(known), float(not attempts)))

        for identity, entry in self.entries.items():
            if identity not in retired:
                append(entry["tree"], entry, 0.0, True)
        for candidate, _ in self.active:
            append(candidate.tree, self.supplemental_stats[candidate.tree.id], candidate.quality, False)
        return Observation(tuple(ids), tuple(trees), tuple(stats), (), (), 0.0, remaining,
                           market=getattr(evaluator, "lower_market", ()))

    def commit(self, proposals):
        archived = {item.tree.id: item for item in self.discoveries}
        hashes = {item.signal_hash for item in self.discoveries}
        self.total_draws += len(proposals)
        self.unavailable_draws.update(dict.fromkeys(self.retired_ids, len(proposals)))
        self.admitted_exposures.update(dict.fromkeys(self.supplemental_stats, len(proposals)))
        for proposal in proposals:
            source = proposal["source_id"]
            if source in self.entries or source in self.supplemental_stats:
                self.drawn[source] += 1
                if proposal["eligible"]:
                    self.produced_qualified.add(source)
            entry = self.entries.get(source) or self.supplemental_stats.get(source, self.new)
            entry["attempts"] += 1
            entry["reward_sum"] += proposal["base_reward"]
            entry["qualified"] += int(proposal["eligible"])
            entry["duplicates"] += int(proposal.get("duplicate", False))
            candidate = proposal["candidate"]
            if (proposal["accepted"] and candidate is not None
                    and (candidate.tree.id not in self.entries or candidate.tree.id in self.suspended_since)
                    and candidate.tree.id not in archived and candidate.signal_hash not in hashes):
                archived[candidate.tree.id] = candidate
                hashes.add(candidate.signal_hash)
        self.discoveries = tuple(sorted(archived.values(), key=lambda item: (-item.quality, item.tree.id))[:self.limit])


class AdaptiveRunner(NodeRunner):
    def task_for(self, phase, iteration):
        if phase == "lower" and iteration < len(self.study.training_tasks):
            ordered = sorted(self.study.training_tasks, key=lambda task: (task["search"]["start"], task["name"]))
            return ordered[iteration]
        return super().task_for(phase, iteration)

    def generate(self, task, count, tag, record=False, background=()):
        settings = self.study.protocol["adaptive_bank"]
        evaluator = self.evaluator(task)
        scoring = evaluator.panels["search"]
        name = task["name"]
        if name not in self.banks:
            self.banks[name] = AdaptiveStartBank(
                self.study.initial, task["pool"], date.fromisoformat(str(scoring.dates[0])),
                date.fromisoformat(str(scoring.ends[-1])), settings["max_additions"],
            )
        bank = self.banks[name]
        bank.refresh(self.banks.values(), settings["recent_label_days"], settings["minimum_exposures"],
                     settings["active_capacity"], settings["low_usage_rate"])
        return build_candidate_pool(
            self.generator, evaluator, bank, self.config, random.Random(seed_number(self.seed, name, tag)),
            self.reference, task, count, tag, self.root, record=record, background=background,
            generator_version=self.state["generator_version"],
        )

    def commit(self):
        super().commit()
        save_json(self.root / "adaptive_banks.json", {
            name: {"pool": bank.pool, "search_start": bank.search_start.isoformat(),
                   "own_search_labels_mature": bank.maturity.isoformat(),
                   "active_count": len(bank.entries) - len(bank.retired_ids) + len(bank.active),
                   "recent_draws": bank.prior_draws, "retained_discoveries": len(bank.discoveries),
                   "waiting_for_space": bank.pending_count, "last_pruned": bank.last_pruned,
                   "suspended_count": len(bank.suspended_since),
                   "retired_formula_ids": bank.retired_ids,
                   "active_additions": [{"formula_id": candidate.tree.id, "search_labels_mature": maturity.isoformat()}
                                        for candidate, maturity in bank.active],
                   "additional_seed_draws": sum(stats["attempts"] for stats in bank.supplemental_stats.values())}
            for name, bank in self.banks.items()
        })


def prepare(source, destination, *, smoke, max_additions, recent_days, minimum_exposures, active_capacity, low_usage_rate,
            continuation=None):
    source_protocol = json.loads(source.read_bytes())
    config = json.loads(source.with_name("config.json").read_bytes())
    if config["lower"]["full_bank_size"] != 3000:
        raise ValueError("This experiment requires the fixed 3000-formula seed library as a starting point")
    settings = dict(source_protocol["settings"])
    node = dict(source_protocol["nodes"][NODE])
    if smoke:
        one_pool = sorted((task for task in config["tasks"] if task["pool"] == "csi500"),
                          key=lambda task: task["search"]["start"])
        config.update(tasks=[one_pool[-6], one_pool[-2]], device="cpu", torch_threads=2)
        config["lower"].update(batch_formulas=8, continuation_samples=2)
        config["upper"].update(pool_attempts=8, seed_screen_limit=12, seed_target=3, episodes_per_batch=2)
        for layer in ("lower", "upper"):
            config[layer]["ppo"]["epochs"] = 1
        settings.update(lower_iterations=2, upper_iterations=1, continuation_iterations=1,
                        pretrain_epochs=0, lower_seconds=600, upper_seconds=600, continuation_seconds=600)
        node["syntax"] = False
    if continuation is not None:
        config["device"] = continuation.get("device", "cpu")
        if config["device"] == "cpu":
            config["torch_threads"] = 2
        if continuation.get("validation_task"):
            settings["continuation_iterations"] = continuation["parent_joint_batches"] + 1
    destination.mkdir(parents=True, exist_ok=True)
    wrapper = {"max_additions": max_additions, "recent_label_days": recent_days, "minimum_exposures": minimum_exposures,
               "low_usage_rate": low_usage_rate, "active_capacity": active_capacity,
               "source": source_protocol["fingerprint"],
               "implementation": file_hash(Path(__file__)),
               "ordered_first_lower_pass": True, "admission": "mature same-pool search labels"}
    old = destination / "protocol.json"
    if old.exists():
        protocol = json.loads(old.read_bytes())
        if (protocol["adaptive_bank"] != wrapper or (protocol["profile"] == "adaptive_smoke") != smoke
                or protocol.get("continuation_lineage") != continuation):
            raise ValueError("An existing adaptive protocol differs from the requested experiment")
        return old
    save_json(destination / "config.json", config)
    resolved = load_selection_config(destination / "config.json")
    dates = dict(source_protocol["dates"], training_tasks=len(resolved["tasks"]), comparison_tasks=len(resolved["tasks"]))
    protocol = {"schema_version": 1, "profile": "adaptive_smoke" if smoke else "adaptive",
                "settings": settings, "dates": dates, "coverage": source_protocol["coverage"],
                "config": resolved, "nodes": {NODE: node}, "training_seeds": [0],
                "adaptive_bank": wrapper, "quantity_penalty": source_protocol["quantity_penalty"]}
    if continuation is not None:
        protocol["continuation_lineage"] = continuation
    protocol["fingerprint"] = digest(protocol)
    shutil.copy2(Path(__file__), destination / "adaptive_bank_source.py")
    save_json(old, protocol)
    return old


def expand_generator(backend, grammar, config, active_capacity):
    starter = backend.policy.starter
    initial = Path(config["initial_library"]).read_bytes().splitlines()
    seed_ids = tuple(grammar.validate(Node.from_dict(json.loads(line)["ast"])).id for line in initial if line.strip())
    replacement = ExpandedStarter(grammar, config["width"], seed_ids,
                                  config["market_width"], starter.exploration, active_capacity).to(backend.device)
    missing, unexpected = replacement.load_state_dict(starter.state_dict(), strict=False)
    if unexpected or not missing or any(not name.startswith("discovered_encoder.") for name in missing):
        raise ValueError("Seed policy parameters do not match the adaptive model")
    backend.policy.starter = replacement
    backend.optimizer = torch.optim.Adam(backend.policy.parameters(), lr=config["lower"]["learning_rate"])
    return backend


def train(protocol, results, *, runner=AdaptiveRunner, task_loader=None):
    original_factory = comparison_training.create_generator
    original_runner = comparison_training.NodeRunner
    original_loader = comparison_training.load_selection_task
    active_capacity = json.loads(protocol.read_bytes())["adaptive_bank"]["active_capacity"]

    def factory(method, grammar, config):
        backend = original_factory(method, grammar, config)
        return expand_generator(backend, grammar, config, active_capacity)

    comparison_training.create_generator = factory
    comparison_training.NodeRunner = runner
    if task_loader is not None:
        comparison_training.load_selection_task = task_loader
    try:
        return run_study(protocol, results, [0], [NODE], train_only=True)
    finally:
        comparison_training.create_generator = original_factory
        comparison_training.NodeRunner = original_runner
        comparison_training.load_selection_task = original_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-additions", type=int, default=128)
    parser.add_argument("--recent-days", type=int, default=180)
    parser.add_argument("--minimum-exposures", type=int)
    parser.add_argument("--active-capacity", type=int, default=DEFAULT_CAPACITY)
    parser.add_argument("--low-usage-rate", type=float, default=DEFAULT_LOW_USAGE_RATE,
                        help="Fraction of eligible draws, e.g. 0.0002 = 0.02%%")
    args = parser.parse_args()
    minimum_exposures = args.minimum_exposures
    if minimum_exposures is None:
        minimum_exposures = 1 if args.smoke else DEFAULT_MINIMUM_EXPOSURES
    if (not 1 <= args.max_additions <= 3000 or args.recent_days < 1 or minimum_exposures < 1
            or args.active_capacity < 3000 or not 0 <= args.low_usage_rate <= 1):
        parser.error("Require a positive age, exposure and archive limit, capacity >= 3000, and usage rate in [0, 1]")
    # Use the importable class name for checkpoint deserialization in other scripts.
    import experiments.dual_ppo.lower.adaptive_bank_study as adaptive_bank_study
    path = prepare(args.source.resolve(), args.output.resolve() / "protocol", smoke=args.smoke,
                   max_additions=args.max_additions, recent_days=args.recent_days,
                   minimum_exposures=minimum_exposures, active_capacity=args.active_capacity,
                   low_usage_rate=args.low_usage_rate)
    print(json.dumps(adaptive_bank_study.train(path, args.output.resolve() / "results"), ensure_ascii=False))


if __name__ == "__main__":
    main()
