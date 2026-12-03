#!/usr/bin/env python3
"""Figures for the journal manuscript (paper/figures/). Palette: categorical slots 1-3 (fixed order E1,E2,E3)."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures"
COL = {"E1": "#2a78d6", "E2": "#eb6834", "E3": "#1baf7a"}
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e8e7e2", "#fcfcfb"


def load(run):
    rs = [json.loads(l) for l in open(ROOT / "runs" / f"{run}-full" / "metrics.jsonl")]
    return ([r for r in rs if r.get("event") == "step"], sorted([r for r in rs if r.get("event") == "eval"], key=lambda r: r["step"]))


def style(ax, title, ylab):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_ylabel(ylab, color=INK2)
    ax.set_xlabel("training step", color=INK2)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = {k: load(k) for k in ("E1", "E2", "E3")}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2), facecolor=BG)
    (a, b), (c, e) = ax
    for k, (st, ev) in d.items():
        ls = "--" if k == "E3" else "-"
        a.plot([r["step"] for r in ev], [r["p"] for r in ev], ls, color=COL[k], lw=2, label=k)
        b.plot([r["step"] for r in ev], [r["acceptability_rate"] for r in ev], ls, color=COL[k], lw=2, label=k)
        # rolling median grad-norm over 25 steps
        xs, ys = [], []
        for i in range(0, len(st), 25):
            w = sorted(r["grad_norm"] for r in st[i:i + 25])
            xs.append(st[min(i + 24, len(st) - 1)]["step"]); ys.append(w[len(w) // 2])
        c.plot(xs, ys, ls, color=COL[k], lw=2, label=k)
        e.plot([r["step"] for r in ev], [r["dev_mean"] for r in ev], ls, color=COL[k], lw=2, label=k)
    e.axhline(0.005, color=INK2, lw=1, ls=":")
    e.annotate("ε floor 0.005", (1900, 0.0042), color=INK2, fontsize=8)
    c.set_yscale("log"); e.set_yscale("log")
    style(a, "(a) Intermediate channels p", "p")
    style(b, "(b) Learning-goal acceptability (reference set, n=64)", "acceptable fraction")
    style(c, "(c) Gradient norm (25-step median, log)", "‖g‖")
    style(e, "(d) Per-step representation drift (log)", "mean ‖z−z*‖/‖z*‖")
    for x in (a, b, c, e):
        for s in (1200, 1600):
            x.axvline(s, color="#c3c2b7", lw=0.8)
        x.legend(frameon=False, fontsize=9)
    a.annotate("E3 data v1→v2", (1210, a.get_ylim()[0] + 300), color=INK2, fontsize=7, rotation=90, va="bottom")
    a.annotate("v2→v3", (1610, a.get_ylim()[0] + 300), color=INK2, fontsize=7, rotation=90, va="bottom")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig2_structure_dynamics.{ext}", dpi=600, facecolor=BG)
    for ext in ("png", "pdf"):
        shutil.copy(ROOT / "docs" / "results" / f"E4_dose_curve.{ext}", FIG / f"fig3_dose_response.{ext}")


if __name__ == "__main__":
    main()
