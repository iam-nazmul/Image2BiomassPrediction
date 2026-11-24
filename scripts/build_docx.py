"""Builds paper/main.docx from paper/main.tex with pandoc (numbers, tables and figures inlined)."""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MACRO_DEFS = re.compile(r"^\\(newcommand\{\\(todo|inputtable|inputfigure)\}|IfFileExists\{tables/numbers).*$", re.M)


def load_numbers(path: Path) -> dict[str, str]:
    return dict(re.findall(r"\\csname res@(.*?)\\endcsname\{(.*?)\}", path.read_text()))


def table_body(path: Path) -> str:
    # pandoc's LaTeX reader does not know adjustbox; the table itself is plain booktabs.
    return "\n".join(l for l in path.read_text().splitlines() if "adjustbox" not in l)


def first_authors(bib: Path) -> dict[str, str]:
    out = {}
    for key, authors in re.findall(r"@\w+\{([^,\s]+),.*?author\s*=\s*\{(.*?)\},\n", bib.read_text(), re.S):
        names = [a.strip() for a in authors.split(" and ")]
        if names[-1] == "others":
            names = names[:1] + ["", ""]
        surname = names[0].split(",")[0].strip("{} ")
        out[key] = surname if len(names) == 1 else (f"{surname} and {names[1].split(',')[0].strip('{} ')}"
                                                      if len(names) == 2 else f"{surname} et al.")
    return out


def expand(tex: str, paper: Path, png_dir: Path, dpi: int) -> str:
    nums = load_numbers(paper / "tables" / "numbers.tex")
    authors = first_authors(paper / "refs.bib")

    def res(m: re.Match) -> str:
        key = "@".join(m.groups())
        if key not in nums:
            raise KeyError(f"\\res key not in numbers.tex: {key}")
        return nums[key]

    def fig(m: re.Match) -> str:
        name, width = m.groups()
        png = png_dir / (Path(name).stem + ".png")
        if not png.exists():
            subprocess.run(["swift", str(ROOT / "scripts" / "pdf2png.swift"), str(paper / "figures" / name),
                            str(png), str(dpi)], check=True)
        if png.stat().st_size > 2_000_000:  # photo figures: JPEG keeps the .docx small
            jpg = png.with_suffix(".jpg")
            subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85", str(png), "--out", str(jpg)],
                           check=True, capture_output=True)
            png = jpg
        return rf"\includegraphics[width={width}]{{{png}}}"

    tex = MACRO_DEFS.sub("", tex)
    # \paragraph would become a numbered heading in Word; keep it as a bold run-in lead.
    tex = re.sub(r"\\paragraph\{([^}]*)\}", r"\\textbf{\1} ", tex)
    tex = re.sub(r"\\citet\{([^}]*)\}", lambda m: f"{authors[m.group(1)]}~\\cite{{{m.group(1)}}}", tex)
    tex = re.sub(r"\\res\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}", res, tex)
    tex = re.sub(r"\\inputtable\{([^}]*)\}", lambda m: table_body(paper / "tables" / f"{m.group(1)}.tex"), tex)
    tex = re.sub(r"\\inputfigure\{([^}]*)\}\{([^}]*)\}", fig, tex)
    return tex.replace(r"\\[4pt]", "")


def reference_doc(path: Path) -> Path:
    """pandoc's default reference.docx with 8 pt table text so the wide result tables fit the page."""
    raw = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], check=True,
                         capture_output=True).stdout
    tmp = path.with_suffix(".orig.docx")
    tmp.write_bytes(raw)
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "word/styles.xml":
                xml = data.decode()
                i = xml.index('w:styleId="Table"')
                j = xml.index("</w:tblPr>", i) + len("</w:tblPr>")
                xml = (xml[:j] + '<w:rPr><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr>' + xml[j:]).replace(
                    '<w:left w:w="108" w:type="dxa" />', '<w:left w:w="60" w:type="dxa" />').replace(
                    '<w:right w:w="108" w:type="dxa" />', '<w:right w:w="60" w:type="dxa" />')
                data = xml.encode()
            zout.writestr(item, data)
    return path


def build(paper: Path, out: Path, dpi: int = 300) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "main.tex"
        src.write_text(expand((paper / "main.tex").read_text(), paper, tmp, dpi))
        subprocess.run(["pandoc", str(src), "-f", "latex", "-t", "docx+native_numbering", "-o", str(out),
                        "--citeproc", "--bibliography", str(paper / "refs.bib"), "--csl", str(paper / "ieee.csl"),
                        "--reference-doc", str(reference_doc(tmp / "reference.docx")),
                        "--number-sections", "--resource-path", f"{paper}:{tmp}"], check=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=str(ROOT / "paper"))
    ap.add_argument("--out", default=str(ROOT / "paper" / "main.docx"))
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    print(f"wrote {build(Path(a.paper), Path(a.out), a.dpi)}")


if __name__ == "__main__":
    main()
