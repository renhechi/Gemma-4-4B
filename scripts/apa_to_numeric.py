#!/usr/bin/env python3
"""Convert an APA author–year manuscript (Markdown) to Elsevier numbered style ([1], [2–4]), as used by
Decision Support Systems. References are renumbered by order of first citation and reformatted
("A.B. Surname, C. Surname, Title, Venue vol (issue) (year) pages, doi.").

  python3 scripts/apa_to_numeric.py in.md out.md   (unmatched citations are reported, never guessed)
"""
import re
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
s = src.read_text()
a = s.index("## References")
b = s.index("\n---", a)
head, refblock, tail = s[:a], s[a:b], s[b:]
refs = [r.strip() for r in refblock.split("\n\n")[1:] if r.strip()]

ORG_ALIAS = {"financial stability board": "financial stability board", "international organization of securities commissions": "international organization of securities commissions",
             "financial supervisory commission": "financial supervisory commission", "european union": "european union", "oecd": "oecd", "google deepmind": "google deepmind"}


def key_of(names, yr):
    n = re.sub(r"\[[^\]]*\]", "", names).strip()
    n = re.split(r" et al\.| & | and ", n)[0].strip().rstrip(",").rstrip(".")
    low = n.lower()
    if low in ORG_ALIAS:
        return (ORG_ALIAS[low], yr)
    return (low.split()[-1] if low.split() else low, yr)


R = {}
for r in refs:
    m = re.match(r"(?P<auth>.+?) \((?P<yr>\d{4}|n\.d\.)\)\. (?P<rest>.*)", r)
    auth = m.group("auth")
    first = auth.split(",")[0].strip() if "," in auth else auth.strip()
    k = key_of(first, m.group("yr"))
    assert k not in R, f"duplicate key {k}"
    R[k] = dict(raw=r, auth=auth, yr=m.group("yr"), rest=m.group("rest"))

order, unmatched = [], []


def num(k):
    if k not in R:
        return None
    if k not in order:
        order.append(k)
    return order.index(k) + 1


def fmt_nums(ns):
    ns = sorted(set(ns))
    out, i = [], 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
            j += 1
        out.append(f"{ns[i]}–{ns[j]}" if j - i >= 2 else ",".join(map(str, ns[i:j + 1])))
        i = j + 1
    return ",".join(out)


ITEM = re.compile(r"^(?P<names>.+?),\s*(?P<yr>\d{4}|n\.d\.)(?P<extra>.*)$")


def paren(m):
    inner = m.group(1)
    items = [x.strip() for x in inner.split(";")]
    pre, ns, extras = [], [], []
    for it in items:
        mm = ITEM.match(it)
        if not mm:
            if re.search(r"\d{4}", it):
                return m.group(0)
            pre.append(it)
            continue
        n = num(key_of(mm.group("names"), mm.group("yr")))
        if n is None:
            if not re.match(r"^[A-Z]", mm.group("names")) or re.search(r"\d", mm.group("names")):
                return m.group(0)  # not a citation, e.g. "(five queries, 2019–2026; ...)"
            unmatched.append(it)
            return m.group(0)
        ns.append(n)
        if mm.group("extra").strip(", "):
            extras.append(mm.group("extra").strip(", "))
    if not ns:
        return m.group(0)
    cite = f"[{fmt_nums(ns)}{', ' + '; '.join(extras) if extras else ''}]"
    return (f"({'; '.join(pre)}) " if pre else "") + cite


NARR = re.compile(r"(?P<names>(?:[A-Z][\w’'\-éë]+ )?[A-Z][\w’'\-éë]+(?: et al\.| (?:and|&) (?:El )?[A-Z][\w’'\-éë]+)?) \((?P<yr>\d{4}|n\.d\.)\)")


def narr(m):
    n = num(key_of(m.group("names"), m.group("yr")))
    if n is None:
        return m.group(0)
    return f"{m.group('names')} [{n}]"


def convert(text):
    text = text.replace("(European Union, 2024, Annex III, point 5(b))", "(European Union, 2024, Annex III, point 5b)")
    out = []
    for line in text.split("\n"):
        line = NARR.sub(narr, line)
        line = re.sub(r"\(([^()]*?(?:\d{4}|n\.d\.)[^()]*?)\)", paren, line)
        out.append(line)
    return "\n".join(out)


head2, tail2 = convert(head), convert(tail)

# ---------- reference formatting (Elsevier numbered) ----------
def authors(auth):
    if "," not in auth:  # organisation or Anonymous
        return auth.rstrip(".")
    auth = auth.rstrip()
    a = auth.replace(", &", ",").replace(" & ", ", ")
    toks = [t.strip() for t in a.split(",")]
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "et al.":
            out.append("et al.")
            i += 1
            continue
        ini = toks[i + 1] if i + 1 < len(toks) else ""
        ini = re.sub(r"\.\s+", ".", ini).strip()
        out.append(f"{ini} {t}".strip())
        i += 2
    if out and out[-1] == "et al.":
        return ", ".join(out[:-1]) + ", et al."
    return ", ".join(out)


def ref_fmt(e):
    au, yr, rest = authors(e["auth"]), e["yr"], e["rest"]
    if au == "Anonymous":
        return f"Anonymous, {rest.strip()} ({yr})."
    doi = ""
    md = re.search(r"\s*(https?://\S+)$", rest)
    if md:
        doi, rest = md.group(1), rest[:md.start()]
    mt = re.match(r"(?P<title>.+?[.?!])\s+\*(?P<venue>[^*]+)\*(?P<after>.*)$", rest)
    if not mt:  # italic title (reports, model cards)
        mi = re.match(r"\*(?P<title>[^*]+)\*(?P<after>.*)$", rest)
        title, after = mi.group("title"), mi.group("after").strip(" .")
        s_ = f"{au}, {title}{', ' + after if after else ''}, {yr}"
        return s_ + (f", {doi}." if doi else ".")
    title, venue, after = mt.group("title").rstrip("."), mt.group("venue"), mt.group("after").strip(" .,")
    after = after.strip()
    if venue.startswith("arXiv"):
        return f"{au}, {title}, {yr}, {venue}."
    mv = re.match(r"(?P<j>.+?), (?P<vol>\d+)$", venue)
    pages = re.sub(r"^,\s*", "", after)
    conf = re.search(r"Proceedings|Conference|Workshop|Findings|Advances in Neural|Congress", venue)
    if conf and not (mv and pages.startswith("(")):
        if mv and "Advances" in mv.group("j"):
            v = f"in: {mv.group('j')}, vol. {mv.group('vol')}"
        else:
            v = f"in: {venue}"
        s_ = f"{au}, {title}, {v}, {yr}" + (f", pp. {pages}" if re.match(r"\d", pages) else (f", {pages}" if pages else ""))
    elif mv:
        iss = re.match(r"\((?P<i>[^)]+)\),?\s*(?P<p>.*)", pages)
        if iss:
            s_ = f"{au}, {title}, {mv.group('j')} {mv.group('vol')} ({iss.group('i')}) ({yr}) {iss.group('p')}".rstrip()
        else:
            s_ = f"{au}, {title}, {mv.group('j')} {mv.group('vol')} ({yr}) {pages}".rstrip()
    else:
        s_ = f"{au}, {title}, {venue}" + (f", {pages}" if pages else "") + f", {yr}"
    return s_ + (f", {doi}." if doi else ".")


uncited = [k for k in R if k not in order]
lines = ["## References", ""] + [f"[{i + 1}] {ref_fmt(R[k])}" + "\n" for i, k in enumerate(order)]
dst.write_text(head2 + "\n".join(lines) + tail2)
print(f"{len(order)} cited references; uncited: {uncited}; unmatched citations: {unmatched}")
