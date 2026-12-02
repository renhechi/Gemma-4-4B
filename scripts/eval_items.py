#!/usr/bin/env python3
"""Per-item external evaluation for significance testing (paired bootstrap / exact McNemar).

Same models, data and scoring as eval_final.py, but keeps per-document NLL (BOS-prefixed) and
per-question correctness. Resumable: one JSON per model in docs/results/items/.
  python3 scripts/eval_items.py E1=runs/E1-full/stop_0.2583Dstar.pt E2=... E3=...
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_final as ef  # noqa: E402

OUT = ef.OUT / "items"


@torch.no_grad()
def doc_nll(m, tok, path, max_len=1024):
    rows = []
    for line in open(path):
        ids = tok(json.loads(line)["text"], add_special_tokens=False, return_tensors="pt")["input_ids"][:, :max_len - 1]
        ids = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], 1).cuda()
        if ids.shape[1] < 16:
            rows.append(None)
            continue
        n = ids.shape[1] - 1
        rows.append([m(input_ids=ids, labels=ids).loss.float().item() * n, n])
    return rows


def qa_items(m, tok):
    qa = [json.loads(l) for l in open(ef.QA)]
    preds = ef.generate(m, tok, [f"{q['context']}\n\n問題：{q['question']}" for q in qa])
    out = []
    for q, p in zip(qa, preds):
        nums = ef._NUM.findall(p.replace(",", ""))
        v = float(nums[0]) if nums else None
        ok = v is not None and (abs(v - q["answer"]) / abs(q["answer"]) <= q["tol"] if abs(q["answer"]) > 1e-9 else abs(v) < q["tol"])
        out.append({"qtype": q["qtype"], "ok": bool(ok), "pred": p})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [("base", None)] + [tuple(a.split("=", 1)) for a in sys.argv[1:]]
    for name, ck in specs:
        f = OUT / f"{name}.json"
        if f.exists():
            print(f"[skip] {name}", flush=True)
            continue
        m, tok = ef.load(ck)
        r = {"ckpt": ck or "base",
             "zh": doc_nll(m, tok, ef.HELD / "zh_heldout.jsonl"),
             "en": doc_nll(m, tok, ef.HELD / "en_heldout.jsonl"),
             "qa": qa_items(m, tok)}
        f.write_text(json.dumps(r, ensure_ascii=False))
        print(name, "done", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
