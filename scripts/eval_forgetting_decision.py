#!/usr/bin/env python3
"""DSS 審查補件(2026-12-17):base / E1 / E2 的
  (1) 一般能力遺忘檢查:TMMLU+ 測試集 67 科 19,680 題,零樣本、chat template,
      以第一個生成位置上 A/B/C/D 四個 token 的 logit 取最大者(不需解析輸出)
  (2) 決策任務:金管會裁罰案 365 件(FinKD 共用,thesis_repo/results/penalty_task),
      closed / precedent(前案檢索 top-3,retrieved.json 由 finkd_env 預先算好)
輸出 docs/results/forgetting_decision.json + docs/results/forgetting_decision_items/*.jsonl

Usage: python3 scripts/eval_forgetting_decision.py [--limit N] [--skip-tmmlu] [--skip-penalty]
"""
from __future__ import annotations
import argparse, csv, glob, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path.home() / "gemma3_pretrain/scripts"))
from eval_final import load, chat  # noqa: E402
from penalty_eval import prompt_text, parse, score, agg  # noqa: E402

OUT = ROOT / "docs/results"; ITEMS = OUT / "forgetting_decision_items"; ITEMS.mkdir(parents=True, exist_ok=True)
TM = ROOT / "data/tmmluplus/data"
PEN = Path.home() / "thesis_repo/results/penalty_task"
SPECS = [("base", None), ("E1", "runs/E1-full/stop_0.2583Dstar.pt"), ("E2", "runs/E2-full/stop_0.2583Dstar.pt"),
         ("E3", "runs/E3-full/final_step2500.pt")]  # 2026-12-18 使用者同意補 E3(同 Table 10 檢查點)


def tmmlu_items(limit):
    items = []
    for f in sorted(glob.glob(str(TM / "*_test.csv"))):
        subj = Path(f).name[:-9]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r.get("answer", "").strip() in "ABCD" and r["answer"].strip():
                items.append({"subject": subj, **r})
    return items[:limit] if limit else items


@torch.no_grad()
def tmmlu(m, tok, items, B=16):
    letters = [tok.encode(x, add_special_tokens=False)[0] for x in "ABCD"]
    tok.padding_side = "left"
    rows = []
    for i in range(0, len(items), B):
        batch = items[i:i + B]
        texts = [chat(tok, f"以下是單選題,請只回答正確選項的字母(A、B、C 或 D)。\n\n{q['question']}\n"
                           f"A. {q['A']}\nB. {q['B']}\nC. {q['C']}\nD. {q['D']}") for q in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False,
                  truncation=True, max_length=2048).to("cuda")
        logits = m(**enc, logits_to_keep=1).logits[:, -1, :]
        pred = logits[:, letters].argmax(-1).tolist()
        for q, p in zip(batch, pred):
            rows.append({"subject": q["subject"], "pred": "ABCD"[p], "gold": q["answer"].strip(),
                         "ok": int("ABCD"[p] == q["answer"].strip())})
    return rows


@torch.no_grad()
def penalty(m, tok, limit, B=4):
    cases = [json.loads(l) for l in open(PEN / "cases.jsonl")]
    ret = json.load(open(PEN / "retrieved.json"))
    for c in cases:
        c["retrieved"] = ret[str(c["id"])]
    sel = cases[:limit] if limit else cases
    tok.padding_side = "left"
    rows = []
    for cond in ("closed", "precedent"):
        for i in range(0, len(sel), B):
            batch = sel[i:i + B]
            enc = tok([chat(tok, prompt_text(c, cases, cond)) for c in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False, truncation=True, max_length=3072).to("cuda")
            g = m.generate(**enc, max_new_tokens=80, do_sample=False)
            for c, out in zip(batch, tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                pred = parse(out)
                rows.append({"cond": cond, "id": c["id"], "aml": c["aml"], **score(c, pred), "pred": pred,
                             "gold_band": c["band"], "out": out[:200]})
    return rows


def mcnemar(a, b):
    from scipy.stats import binomtest
    w = sum(1 for x, y in zip(a, b) if x and not y); l = sum(1 for x, y in zip(a, b) if y and not x)
    return {"wins": w, "losses": l, "p": binomtest(w, w + l, 0.5).pvalue if w + l else 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-tmmlu", action="store_true"); ap.add_argument("--skip-penalty", action="store_true")
    a = ap.parse_args()
    tag = f"_smoke{a.limit}" if a.limit else ""
    items = [] if a.skip_tmmlu else tmmlu_items(a.limit)
    res, per = {}, {}
    for name, ck in SPECS:
        f = ITEMS / f"{name}{tag}.json"
        if f.exists():                                   # resumable per model
            per[name] = json.load(open(f)); print(f"[skip] {name} cached", flush=True); continue
        m, tok = load(str(ROOT / ck) if ck else None)
        r = {}
        if items:
            r["tmmlu"] = tmmlu(m, tok, items)
            print(name, "tmmlu", sum(x["ok"] for x in r["tmmlu"]) / len(r["tmmlu"]), flush=True)
        if not a.skip_penalty:
            r["penalty"] = penalty(m, tok, a.limit)
            for cond in ("closed", "precedent"):
                print(name, cond, agg([x for x in r["penalty"] if x["cond"] == cond]), flush=True)
        json.dump(r, open(f, "w"), ensure_ascii=False)
        per[name] = r
        del m; torch.cuda.empty_cache()

    for name, r in per.items():
        e = res.setdefault(name, {})
        if r.get("tmmlu"):
            t = r["tmmlu"]; subj = {}
            for x in t: subj.setdefault(x["subject"], []).append(x["ok"])
            e["tmmlu_micro"] = round(sum(x["ok"] for x in t) / len(t), 4)
            e["tmmlu_macro"] = round(sum(sum(v) / len(v) for v in subj.values()) / len(subj), 4)
            e["tmmlu_by_subject"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(subj.items())}
        if r.get("penalty"):
            for cond in ("closed", "precedent"):
                rows = [x for x in r["penalty"] if x["cond"] == cond]
                e[f"penalty_{cond}"] = agg(rows)
                aml = [x for x in rows if x["aml"]]
                if aml: e[f"penalty_{cond}_aml"] = agg(aml)
    tests = {}
    for name in per:
        if name == "base": continue
        if per[name].get("tmmlu"):
            tests[f"tmmlu {name} vs base"] = mcnemar([x["ok"] for x in per[name]["tmmlu"]], [x["ok"] for x in per["base"]["tmmlu"]])
        if per[name].get("penalty"):
            for cond in ("closed", "precedent"):
                for k in ("band_ok", "law_ok"):
                    tests[f"penalty {cond} {k} {name} vs base"] = mcnemar(
                        [x[k] for x in per[name]["penalty"] if x["cond"] == cond],
                        [x[k] for x in per["base"]["penalty"] if x["cond"] == cond])
    for name in per:
        if per[name].get("penalty"):
            tests[f"penalty band_ok {name}: precedent vs closed"] = mcnemar(
                [x["band_ok"] for x in per[name]["penalty"] if x["cond"] == "precedent"],
                [x["band_ok"] for x in per[name]["penalty"] if x["cond"] == "closed"])
    res["mcnemar"] = tests
    json.dump(res, open(OUT / f"forgetting_decision{tag}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "tmmlu_by_subject"} for k, v in res.items()},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
