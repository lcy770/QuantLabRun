"""Deterministic, typed action menus for PPO expression editing."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import re

from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.expressions.rpn import RPNKernel, TokenEdit


def load_deepseek_formulas(directory, grammar, *, limit=3000):
    """Read raw generated formulas, with no use of historical screening results."""
    files = sorted(directory.glob("responses/batch_*.json")) + sorted(directory.glob("expanded/responses/batch_*.json"))
    rng = Random(20261218)
    rng.shuffle(files)
    records = {}
    for file in files:
        response = json.loads(file.read_text(encoding="utf-8"))
        expressions = response["factors"]
        indices = rng.sample(range(len(expressions)), min(16, len(expressions)))
        for index in indices:
            expression = expressions[index]
            if not isinstance(expression, str) or re.search(r"\banchor\b", expression):
                continue
            windows = {key: str(rng.choice(grammar.windows)) for key in ("w1", "w2", "w3")}
            expression = re.sub(r"\bw[123]\b", lambda m: windows[m.group()], expression)
            try:
                tree = grammar.parse(expression)
            except (ValueError, SyntaxError, KeyError, TypeError):
                continue
            if tree.node_count < 3:
                continue
            records.setdefault(tree.id, (tree, str(file.relative_to(directory)), index))
            if len(records) >= limit:
                return list(records.values())
    if not records:
        raise ValueError("No compatible unscreened DeepSeek proposals were found")
    return list(records.values())


class SubexpressionKernel(RPNKernel):
    """Mix bounded native actions with independent or contextual expression replacements.

    Menus depend only on the legal input state, the fixed library and the configuration.
    The same ordered action support is available during rollout, PPO replay and continuation.
    """

    def __init__(self, grammar, formulae=(), *, menu_size=48, targeted=()):
        super().__init__(grammar)
        if menu_size < 4:
            raise ValueError("edit menu size must be at least four")
        self.menu_size = menu_size
        self.native_limit = menu_size if not formulae else menu_size // 2
        self.prototypes = defaultdict(set)
        self.contexts = defaultdict(set)
        self.targeted = defaultdict(set)
        self.atoms_by_dim = defaultdict(list)
        for atom in self.atoms:
            self.atoms_by_dim[self.summary(atom.tokens).dimension].append(atom)
        self.wrappers = []
        for name, definition in grammar.definitions.items():
            windowed = grammar.windowed[name]
            operands = definition.arity - int(windowed)
            if operands not in (1, 2):
                continue
            for window in grammar.windows if windowed else (None,):
                tail = ((self.vocabulary[f"window:{window}"],) if windowed else ()) + (self.vocabulary[name],)
                for side in range(operands):
                    self.wrappers.append((name, operands, side, tail))
        for tree in formulae:
            program = self.from_node(tree)
            spans, positions = self.analyze(program)
            for path, index in positions.items():
                span = spans[index]
                dim = span.summary.dimension
                if dim is None or not span.summary.fields:
                    continue
                tokens = program.tokens[span.start:span.stop]
                if len(tokens) >= 3:
                    self.prototypes[dim].add(tokens)
                if path and len(program.tokens) - len(tokens) >= 2:
                    self.contexts[dim].add((program.tokens[:span.start], program.tokens[span.stop:]))
        self.prototypes = {dim: tuple(sorted(items)) for dim, items in self.prototypes.items()}
        self.contexts = {dim: tuple(sorted(items)) for dim, items in self.contexts.items()}
        from single_factor.hierarchical.expressions.ast import Node
        for row in targeted:
            source = self.from_node(grammar.parse(row["source"]))
            replacement = self.from_node(Node.from_dict(row["ast"]))
            self.targeted[source.tokens].add(replacement.tokens)
        self.targeted = {key: tuple(sorted(items)) for key, items in self.targeted.items()}

    def _native_proposals(self, node, rng):
        """Sample structurally different native actions without enumerating thousands of wrappers."""
        tokens, grammar = node.tokens, self.grammar
        symbol = self.symbols[tokens[-1]]
        if symbol == "window":
            return [self.program((self.vocabulary[f"window:{w}"],)) for w in grammar.windows]
        if symbol == "constant":
            return [self.program((self.vocabulary[f"constant:{c}"],)) for c in grammar.constants]
        dim = self.summary(tokens).dimension
        options = []
        if symbol in grammar.fields:
            atoms = self.atoms_by_dim[dim]
            swaps = rng.sample(atoms, min(len(atoms), self.native_limit * 2))
            options.extend(swaps)
        else:
            old = grammar.definitions[symbol]
            options.extend(self.program(tokens[:-1] + (self.vocabulary[name],))
                           for name, definition in grammar.definitions.items()
                           if definition.arity == old.arity and definition.category == old.category)
            spans, _ = self.analyze(node)
            children = [tokens[spans[i].start:spans[i].stop] for i in spans[-1].children
                        if self.symbols[tokens[spans[i].stop-1]] != "window"]
            options.extend(self.program(child) for i, child in enumerate(children)
                           if len(children) <= 2 and all(other in self.atom_tokens for j, other in enumerate(children) if i != j))
        # Distribute wrapper trials over operator kinds and windows before repeating a kind.
        order = rng.sample(self.wrappers, len(self.wrappers))
        for name, operands, side, tail in order[:self.native_limit * 4]:
            if operands == 1:
                options.append(self.program(tokens + tail))
            else:
                atoms = self.atoms_by_dim[dim] if name in {"add", "sub", "max", "min"} else self.atoms
                if atoms:
                    atom = rng.choice(atoms)
                    options.append(self.program((tokens + atom.tokens if side == 0 else atom.tokens + tokens) + tail))
        rng.shuffle(options)
        return options

    @lru_cache(maxsize=2048)
    def menu(self, program, path):
        spans, positions = self.analyze(program)
        span = spans[positions[path]]
        node = self.program(program.tokens[span.start:span.stop])
        dim = span.summary.dimension
        rng = Random(seed_number("subexpression-menu", program.tokens, path, self.menu_size))
        found = {}

        def add(candidate, origin):
            if candidate != node and candidate not in found and self._legal_replacement(program, path, candidate):
                found[candidate] = origin

        for candidate in self._native_proposals(node, rng):
            if len(found) >= self.native_limit:
                break
            add(candidate, "native")
        if dim is not None and span.summary.fields:
            if not path:
                for tokens in self.targeted.get(program.tokens, ()):
                    if len(found) >= self.menu_size:
                        break
                    add(self.program(tokens), "llm_targeted")
            # Give independent replacements and templates involving the original subtree equal room.
            remaining = self.menu_size - len(found)
            direct = self.prototypes.get(dim, ())
            contextual = self.contexts.get(dim, ())
            direct_options = rng.sample(direct, min(len(direct), remaining * 12))
            context_options = rng.sample(contextual, min(len(contextual), remaining * 12))
            before = len(found)
            for tokens in direct_options:
                if len(found) - before >= remaining // 2 or len(found) >= self.menu_size:
                    break
                add(self.program(tokens), "independent")
            for prefix, suffix in context_options:
                if len(found) >= self.menu_size:
                    break
                add(self.program(prefix + node.tokens + suffix), "context")
            # If one type had no compatible examples, fill using the other type.
            for tokens in direct_options:
                if len(found) >= self.menu_size:
                    break
                add(self.program(tokens), "independent")
        if len(found) < self.menu_size:
            for candidate in self._native_proposals(node, rng):
                if len(found) >= self.menu_size:
                    break
                add(candidate, "native")
        if not found:
            # Retain a legal primitive when the bounded generation misses a rare replacement.
            for action in super()._iter_edits(program, path, node):
                if action.replacement != node:
                    found[action.replacement] = "native"
                    break
        if not path:
            found[program] = "hold"
        return tuple((TokenEdit(path, span.start, span.stop, item), origin)
                     for item, origin in sorted(found.items(), key=lambda item: self.text(item[0])))

    def _iter_edits(self, program, path, node):
        yield from (action for action, _ in self.menu(program, path))

    @lru_cache(maxsize=4096)
    def _has_action(self, program, path, node):
        if not path:
            return True
        # The first admissible native proposal is always retained by menu().
        # Avoid constructing the rest of the menu for positions the actor may never select.
        rng = Random(seed_number("subexpression-menu", program.tokens, path, self.menu_size))
        if any(candidate != node and self._legal_replacement(program, path, candidate)
               for candidate in self._native_proposals(node, rng)):
            return True
        return bool(self.menu(program, path))

    def edit_paths(self, program):
        if program in self._cache:
            return super().edit_paths(program)
        return tuple(sorted(path for path, node in self.positions(program).items() if self._has_action(program, path, node)))

    def action_origin(self, program, action):
        return dict(self.menu(program, action.path))[action]


def attach_menu(editor, formulae, menu_size=48, *, targeted=()):
    kernel = SubexpressionKernel(editor.grammar, formulae, menu_size=menu_size, targeted=targeted)
    editor.edit_kernel = editor.actor_encoder.kernel = editor.critic_encoder.kernel = kernel
    return editor
