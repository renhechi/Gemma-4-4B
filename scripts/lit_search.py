#!/usr/bin/env python3
"""Structured literature search (OpenAlex) for the DSS manuscript — reproducible record.
Writes paper/dss/lit/search_<date>.json (query, count, records). Generic User-Agent, no personal data."""
import json, sys, time, urllib.parse, urllib.request
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "paper/dss/lit"
UA = {"User-Agent": "lit-search-script/1.0"}
QUERIES = {
 "Q1_fpt_finance": '("continual pretraining" OR "continued pretraining" OR "further pretraining" OR "domain-adaptive pretraining" OR "continual pre-training" OR "continued pre-training") AND (financial OR finance)',
 "Q2_structure_lm_training": '("language model") AND ("network growth" OR "model growth" OR "neuron addition" OR "structural pruning" OR "channel pruning" OR "dynamic architecture") AND (pretraining OR "pre-training" OR "fine-tuning")',
 "Q3_acceptability_constructive": '("learning goal" OR "acceptable" OR "cramming") AND ("hidden node" OR "hidden nodes" OR "adaptive neural network" OR "constructive") AND (pruning)',
 "Q4_llm_dss_finance": '("large language model" OR "large language models") AND ("decision support") AND (financial OR finance OR banking)',
 "Q5_layer_selective": '("layer freezing" OR "frozen layers" OR "layer-wise" OR "single layer" OR "partial fine-tuning") AND ("language model") AND ("domain adaptation" OR "continual pretraining" OR "further pretraining")',
}
FILTER = "from_publication_date:2019-01-01,to_publication_date:2026-12-31"

def fetch(q, max_pages=4):
    recs, total = [], None
    for page in range(1, max_pages + 1):
        url = ("https://api.openalex.org/works?per-page=200&page=" + str(page) +
               "&filter=" + urllib.parse.quote(FILTER + ",title_and_abstract.search:" + q) +
               "&select=id,doi,title,publication_year,type,primary_location,cited_by_count,authorships")
        for attempt in range(4):
            try:
                d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60)); break
            except Exception as e:
                time.sleep(3 * (attempt + 1)); d = None
        if not d: break
        total = d["meta"]["count"]
        for w in d["results"]:
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            recs.append(dict(id=w["id"], doi=w.get("doi"), title=w.get("title"), year=w.get("publication_year"),
                             type=w.get("type"), venue=src, cites=w.get("cited_by_count"),
                             first_author=(w.get("authorships") or [{}])[0].get("author", {}).get("display_name") if w.get("authorships") else None))
        if len(recs) >= total: break
        time.sleep(1)
    return total, recs

res = {"date": str(date.today()), "source": "OpenAlex API (title_and_abstract.search)", "filter": FILTER, "queries": {}}
for k, q in QUERIES.items():
    total, recs = fetch(q)
    res["queries"][k] = dict(query=q, count=total, records=recs)
    print(k, total, len(recs), flush=True)
(OUT / f"search_{res['date']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
