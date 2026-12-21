#!/usr/bin/env python3
"""2026-12-21 E2-gaincap vs E2-full(step 1–400)對照 + 新增通道增益量測 → docs/results/E2_gaincap_analysis.json"""
import json, torch
from pathlib import Path
R = Path(__file__).resolve().parents[1]
def load(p):
    S = {}
    for l in open(p):
        r = json.loads(l)
        if r.get("event") in ("step", "eval"): S[r["step"]] = r
    return S
g, f = load(R/"runs/E2-gaincap/metrics.jsonl"), load(R/"runs/E2-full/metrics.jsonl")
keys = ["L_train", "p", "grad_norm", "epsilon", "lam", "batch_violations", "L_val", "violation_count",
        "acceptability_rate", "rollback_count", "delta_p_plus", "structuring_trigger_count"]
diffs = [(s, k) for s in sorted(g) if s in f for k in keys if g[s].get(k) != f[s].get(k)]
ck = torch.load(R/"runs/E2-gaincap/latest.pt", map_location="cpu", weights_only=False)
m = ck["mlp"]; P0 = 10240
gw, dw = m["gate_w"].float(), m["down_w"].float()
gain = dw.norm(dim=0) * gw.norm(dim=1); o, n = gain[:P0], gain[P0:]
q = lambda t, x: round(float(torch.quantile(t, x)), 4)
cap = 1.251
w2 = round(sum(float(v.float().pow(2).sum()) for v in m.values()), 1)
end = [json.loads(l) for l in open(R/"runs/E2-gaincap/metrics.jsonl") if '"run_end"' in l][-1]
out = {"steps_compared": len([s for s in g if s in f]), "n_differences": len(diffs),
       "gain_cap": cap, "gain_reject": end["gain_reject"], "run_end": end,
       "step400": {k: g[400].get(k) for k in keys + ["delta_L_t", "generalization_gap"]}, "w_sq_norm_step400": w2,
       "orig_gain": {"median": q(o, .5), "q99": q(o, .99), "max": round(float(o.max()), 3)},
       "added_gain": {"n": len(n), "median": q(n, .5), "q90": q(n, .9), "q99": q(n, .99), "max": round(float(n.max()), 3),
                      "n_above_cap": int((n > cap).sum())},
       "gate_norm_median": {"orig": q(gw[:P0].norm(dim=1), .5), "added": q(gw[P0:].norm(dim=1), .5)},
       "down_norm_median": {"orig": q(dw[:, :P0].norm(dim=0), .5), "added": q(dw[:, P0:].norm(dim=0), .5)}}
json.dump(out, open(R/"docs/results/E2_gaincap_analysis.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "run_end"}, indent=1, ensure_ascii=False))
