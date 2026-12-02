#!/usr/bin/env python3
"""Significance tests on per-item results (docs/results/items/*.json).

PPL: corpus-level PPL = exp(Σ nll / Σ tokens); paired bootstrap over documents (10,000 resamples, seed 0)
     → 95% CI of the relative change vs. reference and two-sided bootstrap p.
QA:  exact two-sided McNemar on paired correctness.
Holm correction within each metric family. Output: docs/results/E_stats.md + E_stats.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
IT = ROOT / "docs" / "results" / "items"
B = 10_000
PAIRS = [("E1", "base"), ("E2", "base"), ("E3", "base"), ("E2", "E1"), ("E3", "E1")]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def ppl_test(a, b, rng):
    keep = [i for i, (x, y) in enumerate(zip(a, b)) if x and y]
    na, ta = np.array([a[i][0] for i in keep]), np.array([a[i][1] for i in keep])
    nb = np.array([b[i][0] for i in keep])
    rel = lambda idx: math.exp((na[idx].sum() - nb[idx].sum()) / ta[idx].sum()) - 1  # PPL_a/PPL_b − 1 (same tokens)
    full = np.arange(len(keep))
    est = rel(full)
    boots = np.array([rel(rng.integers(0, len(keep), len(keep))) for _ in range(B)])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return est, np.percentile(boots, [2.5, 97.5]), max(p, 1 / B), len(keep)


OVERLAP = ROOT / "docs/results/qa_overlap_dfin.json"
LEAK = set(json.loads(OVERLAP.read_text())["items"]) if OVERLAP.exists() else set()


def sel(i, x, qtype):
    """qtype: None (all) | 'extract' | 'compute' | 'clean' (items whose source statement is not in D_fin train)."""
    return qtype is None or (qtype == "clean" and i not in LEAK) or x["qtype"] == qtype


def mcnemar(a, b, qtype=None):
    pa = [(x["ok"], y["ok"]) for i, (x, y) in enumerate(zip(a, b)) if sel(i, x, qtype)]
    b10 = sum(1 for x, y in pa if x and not y)
    b01 = sum(1 for x, y in pa if y and not x)
    p = binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else 1.0
    return b10, b01, p, len(pa)


def main():
    R = {f.stem: json.loads(f.read_text()) for f in IT.glob("*.json")}
    rng = np.random.default_rng(0)
    pairs = [p for p in PAIRS if p[0] in R and p[1] in R]
    out, md = {}, ["# Significance tests (per-item)", "",
                   f"Paired bootstrap over documents (B = {B:,}), exact McNemar; Holm-adjusted within each family.", ""]
    for lang in ("zh", "en"):
        rows = [(a, b, *ppl_test(R[a][lang], R[b][lang], rng)) for a, b in pairs]
        adj = holm([r[4] for r in rows])
        md += [f"## PPL {lang} (BOS)", "", "| comparison | ΔPPL | 95% CI | p | p (Holm) | n docs |", "|---|---|---|---|---|---|"]
        for r, pa in zip(rows, adj):
            md.append(f"| {r[0]} vs {r[1]} | {r[2]:+.2%} | [{r[3][0]:+.2%}, {r[3][1]:+.2%}] | {r[4]:.4f} | {pa:.4f} | {r[5]} |")
            out[f"ppl_{lang}_{r[0]}_vs_{r[1]}"] = dict(rel=r[2], ci=list(r[3]), p=r[4], p_holm=pa, n=r[5])
        md.append("")
    for qt in (None, "extract", "compute", "clean"):
        rows = [(a, b, *mcnemar(R[a]["qa"], R[b]["qa"], qt)) for a, b in pairs]
        adj = holm([r[4] for r in rows])
        name = {None: "overall", "clean": f"non-overlapping items (n = {350 - len(LEAK)})"}.get(qt, qt)
        md += [f"## QA {name} (exact McNemar)", "", "| comparison | acc A | acc B | A✓B✗ | A✗B✓ | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for r, pa in zip(rows, adj):
            acc = lambda k: np.mean([x["ok"] for i, x in enumerate(R[k]["qa"]) if sel(i, x, qt)])
            md.append(f"| {r[0]} vs {r[1]} | {acc(r[0]):.3f} | {acc(r[1]):.3f} | {r[2]} | {r[3]} | {r[4]:.4f} | {pa:.4f} |")
            out[f"qa_{name}_{r[0]}_vs_{r[1]}"] = dict(a_only=r[2], b_only=r[3], p=r[4], p_holm=pa)
        md.append("")
    (ROOT / "docs/results/E_stats.md").write_text("\n".join(md) + "\n")
    (ROOT / "docs/results/E_stats.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
