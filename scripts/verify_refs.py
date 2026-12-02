#!/usr/bin/env python3
"""Verify manuscript references against OpenAlex (title match → year, venue, first author). Generic UA, no personal data.
  python3 scripts/verify_refs.py paper/dss/MANUSCRIPT_DSS.md  → paper/dss/lit/ref_check.md"""
import difflib, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

UA = {"User-Agent": "lit-search-script/1.0"}
src = Path(sys.argv[1]); txt = src.read_text()
refs = txt.split("## References", 1)[1].split("\n---", 1)[0]
refs = [r.strip() for r in refs.split("\n\n") if r.strip() and not r.startswith("Anonymous")]
rows = []
for r in refs:
    m = re.match(r"(.+?)\((\d{4}|n\.d\.)\)\.\s+(.+?)\.\s+\*(.+?)\*", r)
    if not m:
        rows.append((r[:60], "PARSE?", "", "", "")); continue
    auth, yr, title, venue = m.groups()
    url = "https://api.openalex.org/works?per-page=5&search=" + urllib.parse.quote(re.sub(r"[^\w\s-]", " ", title)) + \
          "&select=id,title,publication_year,primary_location,authorships,locations"
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))["results"]
    except Exception as e:
        d = []
    best = max(d, key=lambda w: difflib.SequenceMatcher(None, (w["title"] or "").lower(), title.lower()).ratio(), default=None)
    if not best:
        rows.append((auth.split(",")[0], yr, title[:60], "NOT FOUND", "")); continue
    sim = difflib.SequenceMatcher(None, (best["title"] or "").lower(), title.lower()).ratio()
    fa = (best["authorships"] or [{}])[0].get("author", {}).get("display_name", "") if best["authorships"] else ""
    venues = sorted({((l.get("source") or {}).get("display_name") or "") for l in best.get("locations") or []} - {""})
    flag = []
    if sim < 0.9: flag.append(f"title sim {sim:.2f}: '{best['title'][:70]}'")
    if yr != "n.d." and best["publication_year"] and abs(int(yr) - best["publication_year"]) > 0: flag.append(f"OpenAlex year {best['publication_year']}")
    if fa and fa.split()[-1].lower() not in auth.lower(): flag.append(f"first author {fa}")
    rows.append((auth.split(",")[0], yr, title[:60], "; ".join(flag) or "OK", " / ".join(venues)[:150]))
    time.sleep(0.5)
out = ["# Reference check (OpenAlex)", "", "| First author | Year | Title | Check | Venues in OpenAlex |", "|---|---|---|---|---|"] + \
      ["| " + " | ".join(x.replace("|", "/") for x in r) + " |" for r in rows]
(src.parent / "lit" / "ref_check.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
