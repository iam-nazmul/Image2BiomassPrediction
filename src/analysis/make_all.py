"""Regenerates all paper tables and figures from outputs/."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.analysis import errors, generalization, tables
from src.data import load_train_wide
from src.metric import constraint_violation_rate, split_oof

REF = "E1/ft_dinov2_b"
ENS_MEMBERS = ["E1/ft_dinov2_b", "E1/ft_dinov3_b", "E1/ft_convnext_b", "E1/frozen_dinov2_b_ridge"]
FROZEN_REF_E2 = "frozen_dinov2_b_constrained3_tile_sum"


def _runs(outputs: Path, exp: str) -> list[str]:
    return sorted(p.parent.name for p in (outputs / exp).glob("*/fold_scores.csv") if not p.parent.name.endswith("_debug"))


def _write(df, out: Path, caption: str, ref: str | None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".tex").write_text(tables.to_latex(df, caption, f"tab:{out.stem}", ref))
    print(f"wrote {out.with_suffix('.tex')}")


def _violations(outputs: Path, runs: list[str]) -> pd.DataFrame:
    rows = []
    for r in runs:
        d = outputs / r if "/" in r else outputs / "E2" / r
        for f in sorted(d.glob("oof_seed*.csv")):
            rows.append({"run": r, "seed": f.stem.split("seed")[1],
                         "violation_rate": constraint_violation_rate(split_oof(pd.read_csv(f))[1])})
    return pd.DataFrame(rows)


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
            # Frozen-only ablations are compared against their frozen default, not the fine-tuned ref.
            if exp == "E2" and FROZEN_REF_E2 in names and not any(n.startswith("ft_") for n in names):
                runs, r = names, FROZEN_REF_E2
            else:
                runs, r = ([ref] if ref_ok else []) + names, ref if ref_ok else None
            _write(tables.collect(outputs / exp, runs, r, n_boot), tdir / stem, cap, r)
            done.append(stem)
            if exp == "E2":
                _violations(outputs, runs).to_csv(tdir / "e2_violation.csv", index=False)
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
        members = [m for m in ENS_MEMBERS if (outputs / m / "fold_scores.csv").exists()]
        r = ref if ref in members else None
        _write(tables.collect(outputs / "E6", members + [f"E6/{n}" for n in e6], r, n_boot), tdir / "table6_e6",
               "E6 ensembles (OOF, S1).", r)
        done.append("table6_e6")
    if not done:
        print("no finished runs found; nothing to generate")
        return done
    write_numbers(tdir)
    return done


def _row_key(df: pd.DataFrame, r: pd.Series) -> str:
    if "run" in df:
        return str(r["run"]).split("/")[-1]
    if "by" in df:
        return f"{r['by']}:{r['level']}"
    return str(r.iloc[0])


def write_numbers(tdir: Path) -> Path:
    """Writes tables/numbers.tex so prose cites results as \\res{table}{row}{column}."""
    lines = [r"\providecommand{\res}[3]{\ifcsname res@#1@#2@#3\endcsname\csname res@#1@#2@#3\endcsname"
             r"\else\textbf{??}\fi}"]
    for f in sorted(tdir.glob("*.csv")):
        df = pd.read_csv(f)
        if df.columns[0].startswith("Unnamed"):
            df = df.rename(columns={df.columns[0]: "key"})
        for _, r in df.iterrows():
            key = _row_key(df, r)
            for c in df.columns:
                v = pd.to_numeric(pd.Series([r[c]]), errors="coerce").iloc[0]
                if pd.isna(v):
                    continue
                txt = f"{v * 100:.1f}" if c == "violation_rate" else f"{v:.3f}".rstrip("0").rstrip(".")
                lines.append(rf"\expandafter\def\csname res@{f.stem}@{key}@{c}\endcsname{{{txt}}}")
    out = tdir / "numbers.tex"
    out.write_text("\n".join(lines) + "\n")
    return out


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
