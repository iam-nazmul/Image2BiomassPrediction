"""Pre-submission checks for the LaTeX paper.

    python check_paper.py paper/

Reports:
  - \\todo{...} left in the text
  - \\cite keys missing from refs.bib, and refs.bib entries never cited
  - \\ref/\\label mismatches
  - numbers with 3+ decimals written directly in .tex sections (should come from paper/tables/)
  - tables/figures referenced with \\input/\\includegraphics that do not exist
  - refs.bib entries still marked verified = {no}
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def main(root: Path) -> int:
    tex_files = [p for p in root.rglob("*.tex") if "tables" not in p.parts]
    text = {p: p.read_text(encoding="utf-8", errors="ignore") for p in tex_files}
    all_text = "\n".join(text.values())
    # generated tables define labels too
    table_text = "\n".join(p.read_text(errors="ignore") for p in (root / "tables").glob("*.tex")) if (root / "tables").exists() else ""
    problems = 0

    def report(title: str, items: list[str]) -> None:
        nonlocal problems
        print(f"\n## {title}: {len(items)}")
        for i in items[:30]:
            print("  -", i)
        problems += len(items)

    todos = [f"{p.relative_to(root)}: {m.group(0)[:80]}" for p, t in text.items()
             for m in re.finditer(r"\\todo\{[^}]*\}", t)]
    report("Open \\todo", todos)

    cited = {k.strip() for g in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}", all_text) for k in g.split(",")}
    bib = root / "refs.bib"
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib.read_text())) if bib.exists() else set()
    report("Cited but not in refs.bib", sorted(cited - bib_keys))
    print(f"\n(info) refs.bib entries never cited: {sorted(bib_keys - cited)[:30]}")

    if bib.exists():
        unverified = re.findall(r"@\w+\{([^,\s]+),(?:(?!\n@).)*?verified\s*=\s*\{no\}", bib.read_text(), re.S)
        report("refs.bib entries not yet verified", unverified)

    labels = set(re.findall(r"\\label\{([^}]*)\}", all_text + table_text))
    refs = set(re.findall(r"\\(?:c|C|auto|eq)?ref\{([^}]*)\}", all_text))
    report("\\ref without \\label", sorted(refs - labels))

    hard_nums = [f"{p.relative_to(root)}: {m.group(0)}" for p, t in text.items()
                 for m in re.finditer(r"(?<![\w.\\{])\d+\.\d{3,}(?![\w.])", t)]
    report("Hand-typed precise numbers (check they come from outputs/)", hard_nums)

    missing = []
    for p, t in text.items():
        for m in re.finditer(r"\\(input|include)\{([^}]*)\}", t):
            if "#" in m.group(2):
                continue  # macro definition argument
            f = root / m.group(2)
            if not f.exists() and not f.with_suffix(".tex").exists():
                missing.append(m.group(2))
        for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t):
            if "#" in m.group(1):
                continue
            f = root / m.group(1)
            if not f.exists() and not any(f.with_suffix(s).exists() for s in (".pdf", ".png", ".jpg")):
                missing.append(m.group(1))
    report("Missing input/figure files", missing)

    print(f"\nTotal problems: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
