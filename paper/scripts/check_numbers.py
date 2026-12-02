"""Find hand-typed numbers in the draft: every result must go through a macro of numbers.tex.

Usage (from the paper folder):
    python -I scripts/check_numbers.py            # list hand-typed numbers and placeholders
    python -I scripts/check_numbers.py --final    # also require that no placeholder is left
    python -I scripts/check_numbers.py --ijphm    # check the IJPHM version (main_ijphm.tex, sections_ijphm/)
    python -I scripts/check_numbers.py --lnns     # check the SCI-2027 version (main_lnns.tex, sections_lnns/)

Rules:
- outside math mode, every digit is reported except the patterns in ALLOW (each with its reason);
- in math mode, only numbers with a decimal point or with three or more digits are reported, since
  0, 1, 2 in formulas (x^2, {0,1}, 2\\pi) are constants of the formula, not results.
Exits with status 1 if a number is not explained (or, with --final, if a placeholder is left).
"""
import glob
import re
import sys

# Allowed patterns, each with its reason
ALLOW = [
    (r"F1", "name of the F1 metric"),
    (r"COVID-19", "name of a disease, not a number"),
    (r"[Ff]aults 3, 9 and 15", "Tennessee Eastman fault numbers, not results"),
    (r"12\\,kHz", "name of the CWRU data set (published sampling rate)"),
    (r"48\\,kHz", "stored rate of the CWRU normal files (results/cwru_details.json)"),
    (r"[Vv]ersion 0\.9|v0\.9", "SKAB version"),
    (r"95\\%", "confidence level of an interval"),
    (r"counted from 0|from step 0", "steps are numbered from 0"),
    (r"\{R2\}", "PDF bookmark string of a section title with R^2"),
    (r"commit [0-9a-f]{7}", "commit hash of a cited repository"),
    (r"accessed (\d+ )?November 2026", "access date of a cited web source"),
    (r"Coelho(, Ruzzi, and Coelho| et al\.)(~\(|, )2026", "year of a manuscript cited in a footnote (no archived copy, so not in the reference list)"),
]


def strip(text):
    text = re.sub(r"(?<!\\)%.*", "", text)                        # comments
    text = re.sub(r"\\newcolumntype.*", " ", text)                # table column definitions
    text = re.sub(r"\d+(\.\d+)?(cm|pt|mm|em|ex|in)\b", " ", text)  # layout dimensions
    text = re.sub(r"\\(ref|eqref|label|input|cite[a-z]*|url|includegraphics)(\[[^\]]*\])*\{[^}]*\}", " ", text)
    text = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})*", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)                  # every macro (number macros included)
    return text


def math_spans(text):
    spans = []
    for mm in re.finditer(r"\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]", text, flags=re.S):
        spans.append((mm.start(), mm.end()))
    return spans


def main(final, main_file="main.tex", sections="sections"):
    files = sorted(glob.glob(f"{sections}/*.tex")) + [main_file]
    problems, pend = [], []
    for path in files:
        raw = open(path).read()
        if path == main_file:
            # the title block (author numbers, affiliations) is not a result
            start = "\\maketitle" if "\\maketitle" in raw else "\\begin{document}"
            raw = raw[raw.index(start):]
        for mm in re.finditer(r"\\pending\{", raw):
            line = raw.count("\n", 0, mm.start()) + 1
            pend.append(f"{path}:{line}")
        raw = re.sub(r"\\pending\{[^}]*\}", " ", raw)
        raw = re.sub(r"\\begin\{(equation|align)\*?\}(.*?)\\end\{\1\*?\}", lambda m: "$" + m.group(2) + "$", raw, flags=re.S)
        text = strip(raw)
        for pat, _ in ALLOW:
            text = re.sub(pat, lambda m: " " * len(m.group(0)), text)
        spans = math_spans(text)
        in_math = lambda i: any(a <= i < b for a, b in spans)
        for mm in re.finditer(r"\d+(?:[.,]\d+)*", text):
            tok = mm.group(0)
            if in_math(mm.start()) and "." not in tok and all(len(x) < 3 for x in tok.split(",")):
                continue
            line = text.count("\n", 0, mm.start()) + 1
            ctx = text[max(0, mm.start() - 30): mm.end() + 30].replace("\n", " ")
            problems.append(f"{path}:{line}: '{tok}'  ...{ctx}...")
    pre = open(main_file).read().split("\\begin{document}")[0]
    if re.search(r"\\newcommand\{\\AnonRepo\}\{[^\n]*\\pending", pre):
        for path in files:
            body = open(path).read()
            if path == main_file:
                body = body[body.index("\\begin{document}"):]
            for mm in re.finditer(r"\\AnonRepo\b", body):
                pend.append(f"{path}:{body.count(chr(10), 0, mm.start()) + 1} (anonymized repository link)")
    for p in problems:
        print("HAND-TYPED:", p)
    for p in pend:
        print("PLACEHOLDER:", p)
    print(f"{len(problems)} hand-typed numbers, {len(pend)} placeholders")
    bad = bool(problems) or (final and bool(pend))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if "--ijphm" in sys.argv:
        main("--final" in sys.argv, "main_ijphm.tex", "sections_ijphm")
    elif "--lnns" in sys.argv:
        main("--final" in sys.argv, "main_lnns.tex", "sections_lnns")
    else:
        main("--final" in sys.argv)
