#!/usr/bin/env python3
"""Minimal Markdown → .docx for the journal manuscript (headings, bold/italic, tables, lists, figures).

Usage: python3 scripts/md_to_docx.py paper/MANUSCRIPT_JOURNAL.md [out.docx]
A line containing `figures/<name>.png` embeds that image (path relative to the .md file).
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

INLINE = re.compile(r"(\*\*[^*]+\*\*|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*])|`[^`]+`)")  # "D*" is not italic


def runs(par, text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        elif part.startswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            par.add_run(part)


def set_fonts(doc):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "新細明體")
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        h = doc.styles[name]
        h.font.name = "Times New Roman"
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "標楷體")


def table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
    n = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=n)
    t.style = "Table Grid"
    for i, r in enumerate(cells):
        for j in range(n):
            p = t.cell(i, j).paragraphs[0]
            runs(p, r[j].replace("\\|", "|") if j < len(r) else "")
            for rr in p.runs:
                rr.font.size = Pt(9)
                if i == 0:
                    rr.bold = True
    doc.add_paragraph()


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".docx")
    doc = Document()
    set_fonts(doc)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.5)
    lines = src.read_text().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            blk = []
            while i < len(lines) and lines[i].startswith("|"):
                blk.append(lines[i]); i += 1
            table(doc, blk)
            continue
        if ln.strip() == "---":
            i += 1; continue
        m = re.match(r"^(#{1,4}) (.*)", ln)
        if m:
            lvl = len(m.group(1))
            h = doc.add_heading(m.group(2), level=min(lvl, 3) if lvl > 1 else 0)
            if lvl == 1:
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"^\s*[-*] ", ln):
            runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*] ", "", ln))
        elif re.match(r"^\d+\. ", ln):
            par = doc.add_paragraph()  # literal numbers: Word's List Number would continue across sections
            par.paragraph_format.left_indent = Cm(0.6)
            par.paragraph_format.first_line_indent = Cm(-0.6)
            runs(par, ln)
        elif ln.strip():
            fig = re.search(r"figures/[\w.-]+\.png", ln)
            runs(doc.add_paragraph(), ln)
            if fig and (src.parent / fig.group(0)).exists():
                doc.add_picture(str(src.parent / fig.group(0)), width=Cm(16))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1
    doc.save(out)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
