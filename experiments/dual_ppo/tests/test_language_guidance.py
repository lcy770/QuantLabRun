"""Regression checks for the language-to-program compiler and replayable menus."""
from experiments.dual_ppo.paths import LANGUAGE_ASSETS
import hashlib
import json
from pathlib import Path
from collections import Counter
from random import Random

import pytest
import torch

from experiments.dual_ppo.language.language_guidance import FAMILIES, Guide, GuideCompiler, LanguageGuidedKernel, OPERATORS, attach_language_menu, read_guides
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.generation.models import LowerTask
from experiments.dual_ppo.diagnostics.check_ic_objective import RealFirstEdit


def grammar():
    return Grammar(["close", "open", "daily_return", "gap_return", "TurnoverRate", "pct_TurnoverRate",
                    "relative_range", "return_on_assets", "book_to_price", "cash_to_assets",
                    "operating_cash_to_assets", "log_mcap"], OPERATORS, max_nodes=15)


def plan(kind, family, template, roles, applies=()):
    return Guide.from_record(dict(kind=kind, family=family, intent="Example controlled test",
                                  template=template, roles=roles, applies_to=applies))


def guidance():
    seeds = [plan("seed", family, "sub(ts_mean(x,ws),ts_mean(x,wl))", {"x": "return"})
             for family in FAMILIES]
    edits = [plan("edit", "momentum", "sub(anchor,ts_mean(anchor,wl))", {}, ("return",)),
             plan("edit", "liquidity", "mul(anchor,ts_mean(x,ws))", {"x": "activity"}, ("return",)),
             plan("edit", "valuation", "ts_rank(anchor,wl)", {}, ("valuation",))]
    return (*seeds, *edits)


def test_reject_invalid_programs_and_roles():
    with pytest.raises(ValueError):
        plan("seed", "momentum", "danger(x)", {"x": "return"})
    with pytest.raises(ValueError):
        plan("seed", "momentum", "ts_mean(close,ws)", {})
    with pytest.raises(ValueError):
        plan("edit", "momentum", "ts_mean(x,ws)", {"x": "return"}, ("return",))
    with pytest.raises(ValueError):
        plan("seed", "momentum", "ts_mean(x,ws)", {"x": "unknown"})
    with pytest.raises(ValueError):
        plan("seed", "momentum", "ts_mean(x,ws=5)", {"x": "return"})


def test_typed_grounding_and_repeated_anchor():
    gram = grammar()
    good = plan("seed", "momentum", "sub(ts_mean(x,ws),ts_mean(x,wl))", {"x": "return"})
    bad = plan("seed", "momentum", "add(x,y)", {"x": "price", "y": "return"})
    edit = plan("edit", "momentum", "sub(anchor,ts_mean(anchor,wl))", {}, ("return",))
    compiler = GuideCompiler(gram, [good, bad, edit])
    grounded = list(compiler.ground(good, Random(2)))
    assert grounded and all(b["ws"] < b["wl"] for _, b in grounded)
    assert all(gram.validate(t) == t for t, _ in grounded)
    assert not list(compiler.ground(bad, Random(2)))
    anchor = gram.parse("sub(daily_return,gap_return)")
    changed = list(compiler.ground(edit, Random(2), anchor))
    assert changed and all(tree.children[0] == anchor and tree.children[1].children[0] == anchor for tree, _ in changed)


def test_archive_reproducibility_and_canonical_deduplication():
    compiler = GuideCompiler(grammar(), guidance())
    rows, gaps = compiler.archive(size=24)
    repeat, repeat_gaps = compiler.archive(size=24)
    assert rows == repeat and gaps == repeat_gaps
    assert len({row["id"] for row in rows}) == len(rows)
    assert len(rows) + sum(gaps.values()) == 24
    assert all("intent" in row and row["guide_id"] for row in rows)


def test_guided_menu_legal_and_replayable():
    gram = grammar()
    source = gram.parse("sub(daily_return,gap_return)")
    guides = guidance()
    kernel = LanguageGuidedKernel(gram, guides, menu_size=12)
    clone = LanguageGuidedKernel(gram, guides, menu_size=12)
    program = kernel.from_node(source)
    native_and_guided = []
    for path in kernel.edit_paths(program):
        menu = kernel.menu(program, path)
        assert menu == clone.menu(clone.from_node(source), path)
        assert len([a for a, tag in menu if tag != "hold"]) <= 12
        for action, tag in menu:
            assert kernel.validate(kernel.apply(program, action))
            if tag.startswith("language:"):
                assert kernel.action_guide(program, action) is not None
                native_and_guided.append(tag)
    assert native_and_guided
    torch.manual_seed(19)
    editor = RealFirstEdit(gram, 16, 2, use_task=True, representation="rpn", edit_backend="rpn",
                           learned_stop=True, market_width=0)
    attach_language_menu(editor, guides, menu_size=12)
    task = LowerTask(source, (), (), 0.)
    tree = editor.edit_kernel.from_node(source)
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
    paths, positions, replacements, _ = editor._sampling_distributions(tree, 0, query)
    pos = int(positions.sample())
    atoms, distribution = replacements(pos)
    i = int(distribution.sample())
    row = dict(tree=tree, step=0, task=task, action=atoms[i], position=pos, replacement=i,
               logp=float(positions.logits[pos] + distribution.logits[i]))
    assert abs(float(editor.replay_logp(row)) - row["logp"]) < 2e-5


def test_saved_plan_identity(tmp_path):
    guide = guidance()[0]
    path = tmp_path / "guides.json"
    path.write_text(json.dumps({"guides": [guide.to_record()]}), encoding="utf-8")
    assert read_guides(path) == (guide,)
    row = guide.to_record()
    row["id"] = "incorrect"
    path.write_text(json.dumps({"guides": [row]}), encoding="utf-8")
    with pytest.raises(ValueError):
        read_guides(path)

def test_bundled_language_archives():
    assets = LANGUAGE_ASSETS
    manifest = json.loads((assets / "manifest.json").read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        contents = (assets / name).read_bytes()
        assert len(contents) == entry["bytes"]
        assert hashlib.sha256(contents).hexdigest() == entry["sha256"]
    guides = read_guides(assets / "guides.json")
    assert len(guides) == 153
    for pool in ("csi300", "csi500"):
        gram = Grammar(**json.loads((assets / f"grammar_{pool}.json").read_text(encoding="utf-8")))
        rows = [json.loads(line) for line in (assets / f"seeds_{pool}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == len({row["id"] for row in rows}) == 3000
        assert set(Counter(row["family"] for row in rows).values()) == {250}
        assert len({row["family"] for row in rows}) == 12
        assert all(gram.validate(Node.from_dict(row["ast"])).id == row["id"] for row in rows)
        regenerated, deficits = GuideCompiler(gram, guides).archive()
        assert not deficits and [row["id"] for row in regenerated] == [row["id"] for row in rows]
