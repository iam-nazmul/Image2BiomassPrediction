"""Paper tables generated only from outputs/ (never hand-typed).

    python -m src.analysis.tables E1 --ref b3_dinov2_b_ridge --out paper/tables/table1_e1 [--runs a b c]

For each run: mean ± std of the fold score (all seeds x folds), pooled-OOF score with bootstrap 95% CI,
per-target pooled R2, and a paired-bootstrap comparison against --ref with Holm correction.
The best mean is bolded only if it is significantly better than the reference.
Writes <out>.csv and <out>.tex (booktabs).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.constants import TARGETS
from src.metric import split_oof, weighted_log_r2
from src.stats import bootstrap_ci, compare, load_run, summary

SHORT = {"Dry_Green_g": "Green", "Dry_Dead_g": "Dead", "Dry_Clover_g": "Clover", "GDM_g": "GDM", "Dry_Total_g": "Total"}


def collect(exp_dir: Path, runs: list[str] | None, ref: str | None, n_boot: int) -> pd.DataFrame:
    names = runs or sorted(p.parent.name for p in exp_dir.glob("*/fold_scores.csv"))
    names = [n for n in names if not n.endswith("_debug")]

    def path(n: str) -> Path:  # "E1/ft_dinov2_b" refers to a run of another experiment
        return exp_dir.parent / n if "/" in n else exp_dir / n

    rows = []
    for n in names:
        fs, oof = load_run(path(n))
        m, s, k = summary(fs)
        pt, lo, hi = bootstrap_ci(oof, n=n_boot)
        _, per = weighted_log_r2(*split_oof(oof))
        rows.append({"run": n, "mean": m, "std": s, "n_scores": k, "pooled": pt, "ci_lo": lo, "ci_hi": hi,
                     **{SHORT[t]: per[t] for t in TARGETS}})
    df = pd.DataFrame(rows)
    if ref and ref in df["run"].tolist():
        others = [n for n in df["run"] if n != ref]
        cmp = compare([path(ref), *[path(n) for n in others]], n=n_boot)
        cmp["run"] = others
        df = df.merge(cmp[["run", "diff", "p_holm", "significant"]], on="run", how="left")
        df.loc[df["run"] == ref, ["diff", "significant"]] = [0.0, False]
    return df.sort_values("mean", ascending=False).reset_index(drop=True)


def to_latex(df: pd.DataFrame, caption: str, label: str, ref: str | None) -> str:
    best = df["mean"].idxmax()
    bold_best = "significant" in df and bool(df.loc[best, "significant"])
    lines = [r"\begin{table}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{lcc" + "c" * 5 + ("cc" if "diff" in df else "") + "}", r"\toprule",
             "Run & Score (mean $\\pm$ sd) & Pooled [95\\% CI] & " + " & ".join(SHORT.values())
             + (r" & $\Delta$ vs ref & $p_\mathrm{Holm}$" if "diff" in df else "") + r" \\", r"\midrule"]
    for i, r in df.iterrows():
        name = r["run"].replace("_", r"\_") + (" (ref)" if r["run"] == ref else "")
        score = f"{r['mean']:.3f} $\\pm$ {r['std']:.3f}"
        if i == best and bold_best:
            score = rf"\textbf{{{score}}}"
        cells = [name, score, f"{r['pooled']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]",
                 *[f"{r[c]:.3f}" for c in SHORT.values()]]
        if "diff" in df:
            p = "--" if r["run"] == ref or pd.isna(r.get("p_holm")) else f"{r['p_holm']:.3f}"
            cells += [f"{r['diff']:+.3f}" if pd.notna(r["diff"]) else "--", p]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    ap.add_argument("--caption", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    df = collect(Path(a.outputs) / a.exp, a.runs, a.ref, a.n_boot)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    cap = a.caption or (f"{a.exp}: weighted log-R$^2$ on S1 (5 folds; seeds as listed in each run). "
                        "Pooled = OOF score with bootstrap 95\\% CI. Per-target columns are pooled R$^2$.")
    out.with_suffix(".tex").write_text(to_latex(df, cap, f"tab:{out.stem}", a.ref))
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
