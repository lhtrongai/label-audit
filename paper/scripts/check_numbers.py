"""Tim so go tay trong ban nhap: moi so ket qua phai di qua macro cua numbers.tex.

Cach chay (tu thu muc paper):
    python -I scripts/check_numbers.py            # liet ke so go tay va cho trong
    python -I scripts/check_numbers.py --final    # them dieu kien: khong con cho trong nao

Quy tac:
- ngoai che do toan hoc: moi chu so deu bi bao, tru cac mau trong ALLOW (moi mau co ly do);
- trong che do toan hoc: chi bao so co dau thap phan hoac tu ba chu so tro len, vi 0, 1, 2
  trong cong thuc (x^2, {0,1}, 2\\pi) la hang so cua cong thuc chu khong phai ket qua.
Thoat voi ma 1 neu co so khong giai thich duoc (hoac con cho trong khi --final).
"""
import glob
import re
import sys

# Mau duoc phep, kem ly do
ALLOW = [
    (r"F1", "ten chi so F1"),
    (r"COVID-19", "ten benh, khong phai so"),
    (r"[Ff]aults 3, 9 and 15", "so hieu loi Tennessee Eastman, khong phai ket qua"),
    (r"12\\,kHz", "ten bo du lieu CWRU (tan so lay mau cong bo)"),
    (r"48\\,kHz", "tan so luu file normal CWRU (results/cwru_details.json)"),
    (r"[Vv]ersion 0\.9|v0\.9", "phien ban SKAB"),
    (r"95\\%", "muc tin cay cua khoang"),
    (r"counted from 0|from step 0", "quy uoc danh so buoc tu 0"),
    (r"\{R2\}", "chuoi bookmark PDF cua tieu de muc chua R^2"),
]


def strip(text):
    text = re.sub(r"(?<!\\)%.*", "", text)                        # chu thich
    text = re.sub(r"\\newcolumntype.*", " ", text)                # dinh nghia cot bang
    text = re.sub(r"\d+(\.\d+)?(cm|pt|mm|em|ex|in)\b", " ", text)  # kich thuoc trinh bay
    text = re.sub(r"\\(ref|eqref|label|input|cite[pt]?|citep|citet|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?(\{[^}]*\})*", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)                  # moi macro (ke ca macro so)
    return text


def math_spans(text):
    spans = []
    for mm in re.finditer(r"\$\$.*?\$\$|\$.*?\$|\\\[.*?\\\]", text, flags=re.S):
        spans.append((mm.start(), mm.end()))
    return spans


def main(final):
    files = sorted(glob.glob("sections/*.tex")) + ["main.tex"]
    problems, pend = [], []
    for path in files:
        raw = open(path).read()
        if path == "main.tex":
            raw = raw[raw.index("\\begin{document}"):]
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
    pre = open("main.tex").read().split("\\begin{document}")[0]
    if re.search(r"\\newcommand\{\\AnonRepo\}\{[^\n]*\\pending", pre):
        for path in files:
            body = open(path).read()
            if path == "main.tex":
                body = body[body.index("\\begin{document}"):]
            for mm in re.finditer(r"\\AnonRepo\b", body):
                pend.append(f"{path}:{body.count(chr(10), 0, mm.start()) + 1} (link repo an danh)")
    for p in problems:
        print("SO GO TAY:", p)
    for p in pend:
        print("CHO TRONG:", p)
    print(f"{len(problems)} so go tay, {len(pend)} cho trong")
    bad = bool(problems) or (final and bool(pend))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main("--final" in sys.argv)
