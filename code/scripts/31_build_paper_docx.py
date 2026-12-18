"""Build the paper's .docx (for upload to Google Docs) from docs/paper/draft.md.

Layout (mema, 13 Dec 2026): Times font throughout, black headings, large title with a thin
rule under it, then a two-column front block: "Article Info" sidebar on the left (author,
alias, affiliations, email, website, ORCID, keywords) and the abstract on the right
(justified, first-line indent). The body follows from Section I.

Usage (repo root):  python code/scripts/31_build_paper_docx.py [out.docx]
Needs pandoc on PATH and python-docx + pyyaml.
"""
import os
import re
import subprocess
import sys
import tempfile

import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAPER = os.path.join(ROOT, "docs", "paper")
SRC = os.path.join(PAPER, "draft.md")
REF = os.path.join(PAPER, "reference.docx")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PAPER, "draft.docx")
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)

text = open(SRC, encoding="utf-8").read()
m = re.match(r"---\n(.*?)\n---\n", text, re.S)
meta = yaml.safe_load(m.group(1))
rest = text[m.end():]

abs_m = re.search(r"## Abstract\n\n(.*?)\n\nIndex Terms:\s*(.*?)\n", rest, re.S)
abstract, keywords = abs_m.group(1).strip(), abs_m.group(2).strip().rstrip(".")
notes_m = re.search(r"^> (Notes for the author\..*?)$", rest, re.M)
notes = notes_m.group(1) if notes_m else ""
body = rest[rest.index("## I. Introduction"):]

with tempfile.TemporaryDirectory() as td:
    body_md = os.path.join(td, "body.md")
    open(body_md, "w", encoding="utf-8").write(body)
    tmp = os.path.join(td, "body.docx")
    subprocess.run(["pandoc", body_md, "-o", tmp, "--resource-path", PAPER,
                    "--reference-doc", REF], check=True)
    doc = Document(tmp)

# ---------------------------------------------------------------- styles: Times, black
for st in doc.styles:
    try:
        f = st.font
    except AttributeError:
        continue
    f.name = FONT
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    if st.name.startswith("Heading") or st.name in ("Title", "Caption", "Image Caption", "Table Caption"):
        f.color.rgb = BLACK
for name, size in [("Normal", 11), ("Body Text", 11), ("First Paragraph", 11), ("Compact", 10),
                   ("Heading 2", 13), ("Heading 3", 11.5)]:
    try:
        doc.styles[name].font.size = Pt(size)
    except KeyError:
        pass
for name in ("Body Text", "First Paragraph"):
    try:
        doc.styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    except KeyError:
        pass

# ---------------------------------------------------------------- helpers
def run(p, t, bold=False, italic=False, size=None, sup=False):
    r = p.add_run(t)
    r.bold, r.italic = bold, italic
    r.font.name = FONT
    r.font.color.rgb = BLACK
    if size:
        r.font.size = Pt(size)
    if sup:
        r.font.superscript = True
    return r


def link(p, url, label, size=10):
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(a), FONT)
    c = OxmlElement("w:color"); c.set(qn("w:val"), "1155CC")
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2)))
    for e in (fonts, c, u, sz):
        rpr.append(e)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = label; t.set(qn("xml:space"), "preserve")
    r.append(t); h.append(r); p._p.append(h)


def tight(p, after=0):
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15


def no_borders(table):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


# ---------------------------------------------------------------- front block (built at the end, then moved up)
n_before = len([e for e in doc.element.body if e.tag != qn("w:sectPr")])

t = doc.add_paragraph(); tight(t, 6)
run(t, meta["title"], size=20)

rule = doc.add_paragraph(); tight(rule, 12)
pPr = rule._p.get_or_add_pPr(); bdr = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "1"), ("w:color", "000000")):
    bot.set(qn(k), v)
bdr.append(bot); pPr.append(bdr)

tab = doc.add_table(rows=1, cols=2)
tab.alignment = WD_TABLE_ALIGNMENT.CENTER
tab.autofit = False
no_borders(tab)
L, R = tab.rows[0].cells
L.width, R.width = Inches(2.2), Inches(4.3)

p = L.paragraphs[0]; tight(p, 10); run(p, "Article Info", bold=True, size=11)
p = L.add_paragraph(); tight(p)
run(p, meta["author"], bold=True, size=11)
if meta.get("author_note"):
    run(p, "*", bold=True, size=11, sup=True)
p = L.add_paragraph(); tight(p); run(p, f"“{meta['alias']}”", size=10)
for i, a in enumerate(meta["affiliations"]):
    p = L.add_paragraph(); tight(p)
    run(p, a, italic=True, size=10)
p = L.add_paragraph(); tight(p); run(p, "Email: ", bold=True, size=10)
link(p, "mailto:" + meta["email"], meta["email"])
p = L.add_paragraph(); tight(p); run(p, "Website: ", bold=True, size=10)
link(p, meta["website"], meta["website"])
p = L.add_paragraph(); tight(p); run(p, "ORCID iD: ", bold=True, size=10)
link(p, meta["orcid"], meta["orcid"])
p = L.add_paragraph(); tight(p, 0)
p = L.add_paragraph(); tight(p); run(p, "Keywords:", italic=True, size=10)
p = L.add_paragraph(); tight(p); run(p, keywords[0].upper() + keywords[1:] + ".", italic=True, size=10)

if meta.get("author_note"):
    p = L.add_paragraph(); tight(p, 0)
    p = L.add_paragraph(); tight(p)
    run(p, "*", size=8, sup=True); run(p, meta["author_note"], italic=True, size=8)

ga = os.path.join(PAPER, "figures", "graphical-abstract.png")
if os.path.exists(ga):
    p = L.add_paragraph(); tight(p, 0)
    p = L.add_paragraph(); tight(p)
    p.add_run().add_picture(ga, width=Inches(2.1))
    p = L.add_paragraph(); tight(p)
    run(p, "Closed-loop flights to the 1.3 AU target (refined network solid, BC network dashed; final miss in the legend).", italic=True, size=8)

p = R.paragraphs[0]; tight(p, 6); run(p, "Abstract", bold=True, size=15)
p = R.add_paragraph(); tight(p)
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
p.paragraph_format.first_line_indent = Inches(0.35)
run(p, abstract, size=11)

after = doc.add_paragraph(); tight(after, 6)
if notes:
    n = doc.add_paragraph(); tight(n, 12)
    run(n, notes.replace("`", ""), italic=True, size=9)
    run(n, "  (" + meta.get("version", "") + ")", italic=True, size=9)

body_el = doc.element.body
front = [e for e in body_el if e.tag != qn("w:sectPr")][n_before:]
for i, e in enumerate(front):
    body_el.remove(e)
    body_el.insert(i, e)

doc.save(OUT)
print("wrote", OUT)
