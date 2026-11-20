"""Regenerate every paper table and figure from outputs/ (the `make tables` step of `make reproduce`).

    python -m src.analysis.make_all [--outputs outputs --data data --paper paper]

Experiments without finished runs are skipped with a message, so this is safe to run at any stage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis import errors, generalization, tables
from src.data import load_train_wide

REF = "E1/ft_dinov2_b"


def _runs(outputs: Path, exp: str) -> list[str]:
    return sorted(p.parent.name for p in (outputs / exp).glob("*/fold_scores.csv") if not p.parent.name.endswith("_debug"))


def _write(df, out: Path, caption: str, ref: str | None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".tex").write_text(tables.to_latex(df, caption, f"tab:{out.stem}", ref))
    print(f"wrote {out.with_suffix('.tex')}")


def make_all(outputs: Path, data: Path, paper: Path, ref: str = REF, n_boot: int = 1000) -> list[str]:
    done = []
    tdir = paper / "tables"
    ref_ok = (outputs / ref / "fold_scores.csv").exists()
    e1 = _runs(outputs, "E1")
    if e1:
        r = ref.split("/", 1)[1] if ref.startswith("E1/") and ref_ok else None
        _write(tables.collect(outputs / "E1", e1, r, n_boot), tdir / "table1_e1",
               "E1 foundation-model benchmark on S1 (RQ1).", r)
        done.append("table1_e1")
    for exp, stem, cap in [("E2", "table2_e2", "E2 head parameterization and tiling ablation (RQ2)."),
                           ("E3", "table3_e3", "E3 training-only metadata (RQ3).")]:
        names = _runs(outputs, exp)
        if names:
            runs = ([ref] if ref_ok else []) + names
            _write(tables.collect(outputs / exp, runs, ref if ref_ok else None, n_boot), tdir / stem, cap,
                   ref if ref_ok else None)
            done.append(stem)
    if _runs(outputs, "E4"):
        from src.experiments import E4_PAIRS
        df = generalization.gap_table(outputs, E4_PAIRS, load_train_wide(data / "train.csv"), n_boot)
        if not df.empty:
            df.to_csv(tdir / "table4_e4.csv", index=False)
            (tdir / "table4_e4.tex").write_text(generalization.to_latex(df))
            done.append("table4_e4")
    if ref_ok:
        errors.analyze(outputs / ref, data, paper, "e5_main")
        done.append("e5_main")
    e6 = _runs(outputs, "E6")
    if e6:
        _write(tables.collect(outputs / "E6", e6, None, n_boot), tdir / "table6_e6", "E6 ensembles (OOF, S1).", None)
        done.append("table6_e6")
    if not done:
        print("no finished runs found; nothing to generate")
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    make_all(Path(a.outputs), Path(a.data), Path(a.paper), a.ref, a.n_boot)


if __name__ == "__main__":
    main()
