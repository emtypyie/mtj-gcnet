"""Build an IEEE two-column LaTeX version of the paper from docs/paper/draft.md.

Writes docs/paper/latex/paper.tex (plus the figures it needs are read from docs/paper/figures)
and compiles it with pdflatex to docs/paper/latex/paper.pdf. The .tex is ready for arXiv.

Usage (repo root):  python code/scripts/32_build_paper_latex.py
Needs pandoc, pdflatex with IEEEtran, tabularx, booktabs, newunicodechar; and pyyaml.
"""
import os
import re
import shutil
import subprocess

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PAPER = os.path.join(ROOT, "docs", "paper")
OUTDIR = os.path.join(PAPER, "latex")
FILTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "32_tables.lua")

text = open(os.path.join(PAPER, "draft.md"), encoding="utf-8").read()
m = re.match(r"---\n(.*?)\n---\n", text, re.S)
meta = yaml.safe_load(m.group(1))
rest = text[m.end():]
abstract, keywords = re.search(r"## Abstract\n\n(.*?)\n\nIndex Terms:\s*(.*?)\n", rest, re.S).groups()
body = rest[rest.index("## I. Introduction"):]
body, refs = body.split("## References", 1)
about = ""
if "## About the Author" in refs:
    refs, about = refs.split("## About the Author", 1)
    about = about.strip()
# unicode exponents in the abstract -> maths
abstract = re.sub(r"(\d+(?:\.\d+)?) × 10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
                  lambda mm: "$%s\\times10^{-%s}$" % (mm.group(1), mm.group(2).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))),
                  abstract)


def pandoc(md, extra=()):
    r = subprocess.run(["pandoc", "-f", "markdown-auto_identifiers", "-t", "latex", "--wrap=none", *extra], input=md,
                       capture_output=True, text=True, check=True)
    return r.stdout


def cites(tex):
    tex = re.sub(r"\{\[\}(\d+), ([^{}]+?)\{\]\}", r"\\cite[\2]{r\1}", tex)
    tex = re.sub(r"\{\[\}(\d+)\{\]\}", r"\\cite{r\1}", tex)
    return tex


# ---- body
btex = pandoc(body, ["--lua-filter", FILTER, "--shift-heading-level-by=-1"])
# IEEEtran numbers sections (Roman) and subsections (letters) itself
btex = re.sub(r"\\section\{[IVX]+\. (.*?)\}(\\label\{[^}]*\})?", r"\\section{\1}", btex)
btex = re.sub(r"\\subsection\{[A-Z]\. (.*?)\}(\\label\{[^}]*\})?", r"\\subsection{\1}", btex)
btex = re.sub(r"\\section\{(Acknowledgement|Code and Data Availability)\}(\\label\{[^}]*\})?",
              lambda mm: "\\section*{%s}" % mm.group(1), btex)
btex = re.sub(r"\\subsection\{(.*?)\}\\label\{[^}]*\}", r"\\subsection{\1}", btex)
btex = btex.replace("\\section*{Acknowledgement}", "\\section*{Acknowledgment}")


def fig(mm):
    width, path, cap = mm.group(1), mm.group(2), mm.group(3)
    cap = re.sub(r"^Fig\. \d+\. ", "", cap)
    w = float(width)
    env = "figure*" if w >= 0.99 else "figure"
    size = "\\textwidth" if env == "figure*" else "\\columnwidth"
    if env == "figure*":
        size = "0.85\\textwidth"
    return ("\\begin{%s}[!t]\n\\centering\n\\includegraphics[width=%s]{%s}\n\\caption{%s}\n\\end{%s}"
            % (env, size, os.path.basename(path), cap, env))


btex = re.sub(r"\\begin\{figure\}\n\\centering\n\\includegraphics\[width=([0-9.]+)\\textwidth,height=\\textheight\]\{([^}]*)\}\n\\caption\{(.*?)\}\n\\end\{figure\}",
              fig, btex, flags=re.S)
btex = cites(btex)

# ---- references
items = re.findall(r"^\[(\d+)\] (.+)$", refs, re.M)
bib = ["\\begin{thebibliography}{%d}" % len(items)]
for n, t in items:
    t = re.sub(r"(https?://\S+?)([.,;]?)$", r"<\1>\2", t)
    bib.append("\\bibitem{r%s} %s" % (n, pandoc(t).strip()))
bib.append("\\end{thebibliography}")

orcid_id = meta["orcid"].rstrip("/").rsplit("/", 1)[-1]
author_block = ((("\\hyperlink{about-author}{%s}" if about else "%s") + "\\\\\\footnotesize\\itshape %s\\\\\\upshape Email: \\href{mailto:%s}{%s}\\quad "
                "ORCID: \\href{%s}{%s}\\quad Website: \\href{%s}{%s}")
                % (meta["author"], meta["affiliations"][0], meta["email"], meta["email"], meta["orcid"], orcid_id,
                   meta["website"], meta["website"].split("//")[-1]))
thanks = meta["author_note"].replace("&", "\\&")
if meta.get("doi"):
    author_block += ("\\\\\\footnotesize Preprint, Zenodo, DOI: \\href{https://doi.org/%s}{%s}"
                     % (meta["doi"], meta["doi"]))

doc = r"""\documentclass[journal]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,bm}
\let\boldsymbol\bm
\usepackage{graphicx,booktabs,tabularx,array,textcomp,url}
\usepackage[hidelinks]{hyperref}
\usepackage{newunicodechar}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{Ω}{\ensuremath{\Omega}}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{≤}{\ensuremath{\le}}
\newunicodechar{√}{\ensuremath{\surd}}
\newunicodechar{Σ}{\ensuremath{\Sigma}}
\newunicodechar{Δ}{\ensuremath{\Delta}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
\graphicspath{{../figures/}}
\begin{document}
\title{%(title)s}
\author{%(author_block)s\thanks{%(thanks)s}}
\markboth{}{%(author)s: %(short)s}
\maketitle
\begin{abstract}
%(abstract)s
\end{abstract}
\begin{IEEEkeywords}
%(keywords)s
\end{IEEEkeywords}

%(body)s

%(bib)s

%(about)s
\end{document}
""" % dict(title=meta["title"], author=meta["author"], author_block=author_block, thanks=thanks,
           short="Closed-Loop Neural Guidance on MTJ Crossbars",
           abstract=cites(pandoc(abstract)).strip(), keywords=keywords.strip().rstrip("."),
           body=btex, bib="\n\n".join(bib),
           about=("\\section*{About the Author}\\hypertarget{about-author}{}\n" + pandoc(about)) if about else "")

os.makedirs(OUTDIR, exist_ok=True)
open(os.path.join(OUTDIR, "paper.tex"), "w", encoding="utf-8").write(doc)
for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                       cwd=OUTDIR, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
        raise SystemExit("pdflatex failed")
for ext in (".aux", ".log", ".out"):
    p = os.path.join(OUTDIR, "paper" + ext)
    if os.path.exists(p):
        os.remove(p)
print("wrote", os.path.join(OUTDIR, "paper.pdf"))
