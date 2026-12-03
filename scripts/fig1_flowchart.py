#!/usr/bin/env python3
"""Figure 1: LGDSRFPA workflow (one training step, single gated-FFN layer). → paper/figures/fig1_workflow.{png,pdf}"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = Path(__file__).resolve().parent.parent / "paper" / "figures"
INK, INK2 = "#0b0b0b", "#52514e"
FILL = {"opt": "#dbe8f8", "ctrl": "#fbe3d6", "nt": "#d6f0e5", "fb": "#ecebe6", "dec": "#ffffff"}
fig, ax = plt.subplots(figsize=(10, 6.4))
ax.set_xlim(0, 104); ax.set_ylim(0, 64); ax.axis("off")


def box(x, y, w, h, text, kind, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL[kind], ec=INK2, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", linespacing=1.3)


def diamond(x, y, w, h, text):
    ax.add_patch(plt.Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], fc=FILL["dec"], ec=INK2, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK, linespacing=1.3)


def arrow(p, q, label=None, lx=0, ly=0, cs="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.1, connectionstyle=cs))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=8.5, color=INK2, ha="center", style="italic")


box(50, 59, 52, 6, "Frozen layers 1–41 of Gemma-4-E4B  →  trainable gated FFN of layer 42\n(d = 2,560; p₀ = 10,240 intermediate channels)", "fb", fs=8.5)
box(50, 48.5, 50, 6, "Step 1. Weight-Tuning\nAdamW on L_CLM (+ λ‖w‖² during Network-Tuning)", "opt", bold=False)
diamond(50, 35.5, 60, 12, "Learning goal on reference set R (|R| = 64):\nδ_c = ‖z_c − z*_c‖ / ‖z*_c‖ ≤ ε  for all c?")
box(17, 21, 30, 15, "Step 2. Structuring\n\n① Selecting: violating sample κ\n    with the smallest δ\n② Isolating: search (γ, ζ) separating κ\n③ Node-Adding: p ← p + 1\n    (roll back if not repaired)", "ctrl", fs=8.5)
box(83, 21, 30, 15, "Step 3. Network-Tuning\n\n① Weight-Regularizing: add λ‖w‖²\n② Node-Pruning: remove 32 channels\n    in ascending saliency order\n③ Learning goal still met? keep;\n    else restore, Fail ← Fail + 1", "nt", fs=8.5)
box(50, 7, 62, 6.5, "Step 4. Feedback: refresh z* ← current outputs (moving reference);\nε ← max(0.005, 0.95ε) after a clean check, else hold ε", "fb", fs=8.5)

arrow((50, 56), (50, 51.6))
arrow((50, 45.4), (50, 41.6))
arrow((20, 35.5), (14, 28.9), "no (violations)", lx=-7, ly=1, cs="arc3,rad=0.15")
arrow((80, 35.5), (86, 28.9), "yes (all acceptable)", lx=8, ly=1, cs="arc3,rad=-0.15")
arrow((17, 13.1), (30, 10.6), cs="arc3,rad=0.2")
arrow((83, 13.1), (70, 10.6), cs="arc3,rad=-0.2")
ax.plot([81.4, 101, 101], [7, 7, 48.5], color=INK2, lw=1.1, ls="--")
ax.annotate("", xy=(75.4, 48.5), xytext=(101, 48.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, ls="--"))
ax.text(102, 40, "next step", fontsize=8.5, color=INK2, style="italic", rotation=90, va="center")
FIG.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"fig1_workflow.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
print("ok")
