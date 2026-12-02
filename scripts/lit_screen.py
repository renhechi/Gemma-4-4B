#!/usr/bin/env python3
"""Deduplicate + rule-based title/abstract screening of the OpenAlex search (PRISMA counts).
Reads paper/dss/lit/search_<date>.json; fetches abstracts (OpenAlex, generic UA); writes screen.json + PRISMA.md."""
import glob, json, re, time, urllib.parse, urllib.request
from pathlib import Path

LIT = Path(__file__).resolve().parent.parent / "paper/dss/lit"
UA = {"User-Agent": "lit-search-script/1.0"}
S = json.load(open(sorted(glob.glob(str(LIT / "search_*.json")))[-1]))
norm = lambda t: re.sub(r"[^a-z0-9]+", "", (t or "").lower())[:90]

# 1) identification and de-duplication (DOI, then normalised title: preprint/proceedings/Zenodo versions)
ident = sum(len(v["records"]) for v in S["queries"].values())
by = {}
for k, v in S["queries"].items():
    for r in v["records"]:
        key = norm(r["title"])
        if key in by:
            by[key]["q"].add(k)
            if (r["type"] == "article" and by[key]["type"] != "article"): by[key].update({x: r[x] for x in r}, q=by[key]["q"])
            continue
        by[key] = dict(r, q={k})
recs = list(by.values())

# 2) abstracts
def abstract(inv):
    if not inv: return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)
cache = LIT / "abstracts.json"
ab = json.loads(cache.read_text()) if cache.exists() else {}
todo = [r["id"].rsplit("/", 1)[1] for r in recs if r["id"].rsplit("/", 1)[1] not in ab]
for i in range(0, len(todo), 50):
    ids = "|".join(todo[i:i + 50])
    url = "https://api.openalex.org/works?per-page=50&filter=openalex_id:" + urllib.parse.quote(ids) + "&select=id,abstract_inverted_index"
    d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
    for w in d["results"]: ab[w["id"].rsplit("/", 1)[1]] = abstract(w.get("abstract_inverted_index"))
    time.sleep(1)
cache.write_text(json.dumps(ab, ensure_ascii=False))

# 3) screening rules (title + abstract)
R = {
 "lm": r"language model|\bllms?\b|\bbert\b|transformer|gpt",
 "fin": r"financ|banking|\bbanks?\b|stock|investment|investor|accounting|auditing|credit (risk|scor)|10-k|annual report|\besg\b|fintech|trading|\btax\b",
 "fpt": r"continu\w* pre-?train|further pre-?train|domain-adaptive pre-?train|\bdapt\b|continued pre-?train",
 "param": r"fine-?tun|pre-?train(ing|ed)? (on|with|a|the|our)|continu\w* pre-?train|\blora\b|parameter-efficient|instruction[- ]tun|distill|we train",
 "struct": r"\bprun(e|ed|ing)\b|model growth|network growth|grow(ing|s|n)? (the )?(model|network|architecture)|neuron addition|add(ing|ed|s)? (new )?(neurons|nodes|units|layers|channels)|(depth|width) (expansion|growth)|layer (scaling|stacking|expansion)|progressive (training|stacking|growth)",
 "goal": r"learning goal|acceptab\w* (loss|error|performance)|target loss|loss threshold|error tolerance",
 "nonlm": r"\bvision transformer|\bvit\b|image|segmentation|gesture|smart contract|time series|mri|acoustic",
}
has = lambda r, k: bool(re.search(R[k], (r["title"] or "") + " " + ab.get(r["id"].rsplit("/", 1)[1], ""), re.I))
excl = {"non-research record (dataset/paratext/editorial)": 0, "no abstract": 0, "not a text language model": 0, "off-topic (no parameter adaptation and no structural change)": 0}
inc = []
for r in recs:
    a = ab.get(r["id"].rsplit("/", 1)[1], "")
    r["q"] = sorted(r["q"])
    if r["type"] in ("dataset", "paratext", "editorial", "erratum", "other", "software") or re.search(r"^editorial|conference.*proceedings|ecai 20", r["title"] or "", re.I):
        excl["non-research record (dataset/paratext/editorial)"] += 1; continue
    if len(a) < 200:
        excl["no abstract"] += 1; continue
    if not has(r, "lm") or (has(r, "nonlm") and not re.search(r"language model|llm", r["title"] or "", re.I)):
        excl["not a text language model"] += 1; continue
    tags = {k for k in ("fin", "fpt", "param", "struct", "goal") if has(r, k)}
    if not ({"fpt", "param", "struct"} & tags):
        excl["off-topic (no parameter adaptation and no structural change)"] += 1; continue
    r["tags"] = sorted(tags); inc.append(r)

cells = {
 "C1 finance × continued/further pretraining": [r for r in inc if {"fin", "fpt"} <= set(r["tags"])],
 "C2 structural change (growth/pruning) during LM training": [r for r in inc if "struct" in r["tags"]],
 "C3 finance × structural change": [r for r in inc if {"fin", "struct"} <= set(r["tags"])],
 "C4 finance × FPT × structural change": [r for r in inc if {"fin", "fpt", "struct"} <= set(r["tags"])],
 "C5 structural change × explicit learning goal/threshold": [r for r in inc if {"struct", "goal"} <= set(r["tags"])],
 "C6 LLM financial decision support that updates parameters": [r for r in inc if "Q4_llm_dss_finance" in r["q"] and "param" in r["tags"]],
 "C7 LLM financial decision support × continued pretraining": [r for r in inc if "Q4_llm_dss_finance" in r["q"] and "fpt" in r["tags"]],
 "C8 LLM financial decision support × structural change": [r for r in inc if "Q4_llm_dss_finance" in r["q"] and "struct" in r["tags"]],
}
q4 = [r for r in recs if "Q4_llm_dss_finance" in r["q"]]
md = ["# Literature search and screening (PRISMA 2020 flow)", "",
      f"Source: {S['source']}; run {S['date']}; filter {S['filter']}.", "",
      "| Query | String | Hits |", "|---|---|---|"] + \
     [f"| {k} | `{v['query']}` | {v['count']} |" for k, v in S["queries"].items()] + \
     ["", f"- Records identified: {ident}", f"- After de-duplication (DOI/normalised title, incl. preprint–proceedings versions): {len(recs)}"] + \
     [f"- Excluded — {k}: {v}" for k, v in excl.items()] + \
     [f"- Records eligible after title/abstract screening: {len(inc)}", "", "## Evidence cells", ""] + \
     [f"- {k}: **{len(v)}**" for k, v in cells.items()] + \
     [f"- Q4 (LLM × decision support × finance) after de-dup: {len(q4)}; of these updating model parameters: {len(cells['C6 LLM financial decision support that updates parameters'])}", ""]
for k, v in cells.items():
    md += [f"### {k}", ""] + [f"- {r['first_author']} ({r['year']}). {r['title']}. *{r['venue']}*. {r['doi'] or r['id']} [{','.join(r['tags'])}]" for r in sorted(v, key=lambda r: -(r['cites'] or 0))] + [""]
(LIT / "PRISMA.md").write_text("\n".join(md))
(LIT / "screen.json").write_text(json.dumps(dict(excl=excl, included=inc, cells={k: [r["id"] for r in v] for k, v in cells.items()}), ensure_ascii=False, indent=0))
print("\n".join(md[:40]))
