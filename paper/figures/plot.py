"""Generate the editable vector figures from the archived experiments."""
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / "var/reports"
INK = "#172432"
BLUE = "#205781"
GREEN = "#17776d"
RED = "#a83f46"
GRAY = "#67717b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 7.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.edgecolor": "#9ba5ad",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def read(path):
    return json.loads(path.read_bytes())


def output(figure, name):
    for extension in ("pdf", "svg"):
        figure.savefig(HERE / f"{name}.{extension}", bbox_inches="tight", pad_inches=.035)
    plt.close(figure)


def box(ax, x, y, width, height, title, subtitle, color, fill):
    patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04,rounding_size=0.11",
                           facecolor=fill, edgecolor=color, linewidth=.9)
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * .68, title, ha="center", va="center", fontsize=8, weight="bold")
    ax.text(x + width / 2, y + height * .28, subtitle, ha="center", va="center", fontsize=6.5)


def arrow(ax, start, end, color=GRAY, dashed=False):
    style = (0, (3, 2)) if dashed else "solid"
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=color, linewidth=1.0,
                                 linestyle=style, mutation_scale=11, shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(6.9, 2.16))
    ax.set(xlim=(0, 16), ylim=(0, 4.3))
    ax.axis("off")
    coords = [.14, 4.15, 8.16, 12.17]
    width = 3.65
    for i, (title, purpose) in enumerate((("F  Direction", "Lock signal sign"), ("G  Admission", "Score and admit programs"),
                                         ("A  Observation", "Candidate statistics"),
                                         ("R  Feedback", "Evaluate the chosen set"))):
        box(ax, coords[i], 3.2, width, .84, title, purpose, BLUE, "#edf3f9")
        if i:
            arrow(ax, (coords[i] - .31, 3.62), (coords[i] - .06, 3.62), BLUE)
    lower_y = 1.03
    box(ax, coords[0], lower_y, width, 1.0, "Lower PPO", "Seed, perturb, edit, stop", GREEN, "#e9f4f0")
    box(ax, coords[1], lower_y, width, 1.0, "Candidate pool", "Screen and deduplicate", GRAY, "#f2f4f6")
    box(ax, coords[2], lower_y, width, 1.0, "Upper PPO", "Add or stop", GREEN, "#e9f4f0")
    box(ax, coords[3], lower_y, width, 1.0, "Selected subset", "Equal weights and credit", GRAY, "#f2f4f6")
    for x in coords[1:]:
        arrow(ax, (x - .31, 1.53), (x - .06, 1.53))
    for x in coords[1:]:
        arrow(ax, (x + width / 2, 3.16), (x + width / 2, 2.11), BLUE)
    ax.plot([13.99, 13.99], [1.0, .52], color=RED, linestyle="--", linewidth=1)
    ax.plot([1.97, 13.99], [.52, .52], color=RED, linestyle="--", linewidth=1)
    arrow(ax, (1.97, .52), (1.97, .98), RED, dashed=True)
    ax.text(7.98, .16, "During alternation, send fixed-set deletion credit to the lower actor by proposal ID",
            ha="center", fontsize=7, color=RED)
    output(fig, "architecture")


def continuation():
    source = read(REPORTS / "ppo_walk_forward_20261206/continuation-sensitivity.json")["summary"]
    samples = sorted(map(int, source))
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.45, 1.55))
    fig.subplots_adjust(wspace=.62, bottom=.25)
    for ax, unit, title, color in ((left, "stdev", "Return s.d. (×10⁻³)", BLUE),
                                   (right, "seconds_per_state", "Time (ms/state)", GREEN)):
        values = [1000 * source[str(size)][unit] for size in samples]
        ax.plot(np.arange(len(samples)), values, color=color, marker="o", markersize=3.5, linewidth=1.4)
        ax.set(xticks=range(len(samples)), xticklabels=samples, ylabel=title, xlabel="Samples per state")
        ax.grid(axis="y", color="#dfe6eb", linewidth=.6)
        ax.tick_params(labelsize=6.8, length=2)
    output(fig, "continuation")


def training():
    fig, ax = plt.subplots(figsize=(3.45, 1.8))
    ax.set(xlim=(0, 9), ylim=(0, 4.5))
    ax.axis("off")
    phases = (
        (3.65, "1  Restoration warm-up", "Recover valid expressions from legal corruptions"),
        (2.61, "2  Lower PPO", "Optimize quality and cost with set credit disabled"),
        (1.57, "3  Upper PPO", "Freeze the editor and train on a fixed candidate pool"),
        (.53, "4  Alternating updates", "Credit lower proposals, update, rebuild, update upper"),
    )
    for idx, (y, title, purpose) in enumerate(phases):
        box(ax, .3, y, 8.4, .76, title, purpose, GREEN if idx == 3 else BLUE,
            "#e9f4f0" if idx == 3 else "#eef3f8")
        if idx < len(phases) - 1:
            arrow(ax, (4.5, y - .035), (4.5, y - .255))
    ax.text(4.5, .15, "Final evaluation uses locked programs and held-out outcomes", ha="center", fontsize=6.7)
    output(fig, "training")


def valuation():
    report = read(REPORTS / "upper_valuation_bridge_20261212/valuation-gap-ablation.json")
    modes = ("native_valuation", "causal_estimates", "hold_if_sparse")
    fig, ax = plt.subplots(figsize=(3.45, 1.6))
    for idx, (pool, label, color) in enumerate((("csi300", "CSI 300", BLUE), ("csi500", "CSI 500", GREEN))):
        values = [100 * report[pool]["realized"][mode]["metrics"]["frozen_ppo"]["standard"]["relative_excess"]
                  for mode in modes]
        ax.bar(np.arange(3) + (idx - .5) * .30, values, width=.29, label=label, color=color)
    ax.set(xticks=range(3), xticklabels=("Native gaps", "As-of estimates", "Hold if sparse"), ylabel="Net excess (%)", ylim=(-13, 21))
    ax.axhline(0, linewidth=.65, color=GRAY)
    ax.grid(axis="y", color="#dfe6eb", linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=6.6, ncols=2)
    ax.tick_params(labelsize=6.8, length=2)
    output(fig, "valuation_case")


def utility_transfer():
    reports = REPORTS / "ppo_causal_diagnosis_20261208"
    labels, past, concurrent = [], [], []
    for year in (2023, 2024, 2025):
        pools = read(reports / f"{year}.json")["pools"]
        for pool, index in (("csi300", "300"), ("csi500", "500")):
            result = pools[pool]["upper"]
            labels.append(f"{year} · {index}")
            past.append(result["known_A_utility_vs_forward_net_excess_rank_correlation"])
            concurrent.append(result["forward_IC_utility_vs_forward_net_excess_rank_correlation"])

    figure, axis = plt.subplots(figsize=(3.40, 2.03))
    rows = np.arange(len(labels))
    axis.hlines(rows, past, concurrent, color="#c8cfd5", linewidth=1)
    axis.scatter(past, rows, color=BLUE, marker="o", s=22, label="Available at selection", zorder=3)
    axis.scatter(concurrent, rows, color=GREEN, marker="D", s=20, label="Measured during trading", zorder=3)
    axis.axvline(0, color=GRAY, linewidth=.65, linestyle="--")
    axis.set(yticks=rows, yticklabels=labels, xlim=(-1, 1), xticks=(-1, -.5, 0, .5, 1),
             xlabel="Spearman correlation with net excess")
    axis.invert_yaxis()
    axis.tick_params(labelsize=7, length=2)
    axis.legend(loc="lower center", bbox_to_anchor=(.50, 1.02), frameon=False, fontsize=6.5,
                ncols=2, columnspacing=1)
    output(figure, "utility_transfer")


def attribution():
    run = ("var/experiments/market_dual_csi_history_adaptive_gpu_20261201/"
           "results/seed_0/nodes/market_dual_ppo/training_history.json")
    updates = [row for row in read(ROOT / run) if row.get("stage") == "lower" and row.get("eta_effective") == 1]
    feedback = [record for row in updates for record in row["feedback"]]
    residual = max(abs(row["reward"] - row["base_reward"] - row["contribution"]) for row in feedback)
    assert residual < 1e-12
    signs = Counter(-1 if row["contribution"] < -1e-12 else 1 if row["contribution"] > 1e-12 else 0
                    for row in feedback)
    assert (len(updates), len(feedback), signs[-1], signs[0], signs[1]) == (274, 1644, 235, 1206, 203)
    fig, ax = plt.subplots(figsize=(3.45, 1.37))
    bars = ax.barh(["Negative", "Zero", "Positive"], [signs[-1], signs[0], signs[1]], color=[RED, GRAY, GREEN])
    ax.bar_label(bars, padding=4, fontsize=7)
    ax.set(xlim=(0, 1380), xlabel="Logged proposals")
    ax.grid(axis="x", color="#dfe6eb", linewidth=.6)
    ax.set_axisbelow(True)
    output(fig, "attribution")
    snapshot = dict(updates=len(updates), proposals=len(feedback), negative=signs[-1], zero=signs[0], positive=signs[1],
                    maximum_arithmetic_residual=residual, source=run)
    (HERE / "attribution_counts.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    architecture()
    training()
    continuation()
    utility_transfer()
    valuation()
    attribution()
