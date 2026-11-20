"""Table 4: random/grouped split (S1) vs leave-one-state-out (S2) generalization gap (RQ4, H4).

    python -m src.analysis.generalization --out paper/tables/table4_e4

For each E4 run and its S1 counterpart (src.experiments.E4_PAIRS):
  S1 pooled score, S2 pooled score, gap (S2 - S1) with paired bootstrap 95% CI over the same images,
  and the pooled S2 score of each held-out state.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data import load_train_wide
from src.metric import split_oof, weighted_log_r2
from src.stats import load_run, paired_bootstrap


def gap_table(outputs: Path, pairs: dict[str, str], wide: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    state = wide.set_index("image_id")["State"]
    rows = []
    for s2_name, s1_name in pairs.items():
        s2_dir, s1_dir = outputs / "E4" / s2_name, outputs / s1_name
        if not (s2_dir / "fold_scores.csv").exists() or not (s1_dir / "fold_scores.csv").exists():
            continue
        _, oof2 = load_run(s2_dir)
        _, oof1 = load_run(s1_dir)
        s1 = weighted_log_r2(*split_oof(oof1))[0]
        s2 = weighted_log_r2(*split_oof(oof2))[0]
        diff, lo, hi, p = paired_bootstrap(oof1, oof2, n=n_boot)
        row = {"run": s2_name, "s1_run": s1_name, "S1": s1, "S2": s2, "gap": diff, "gap_lo": lo, "gap_hi": hi, "p": p}
        for st, g in oof2.assign(State=oof2["image_id"].map(state)).groupby("State"):
            row[f"S2_{st}"] = weighted_log_r2(*split_oof(g))[0] if len(g) > 2 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def to_latex(df: pd.DataFrame) -> str:
    states = [c for c in df.columns if c.startswith("S2_")]
    head = ["Model", "S1", "S2 (LOSO)", "Gap [95\\% CI]", *[c[3:] for c in states]]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Generalization to unseen states. S1: grouped 5-fold CV; S2: leave-one-state-out. "
             r"Gap = S2 $-$ S1 on the same images, paired bootstrap 95\% CI. Per-state columns: pooled "
             r"score of the held-out state.}", r"\label{tab:table4_e4}",
             r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = [r["run"].replace("_", r"\_"), f"{r['S1']:.3f}", f"{r['S2']:.3f}",
                 f"{r['gap']:+.3f} [{r['gap_lo']:+.3f}, {r['gap_hi']:+.3f}]", *[f"{r[c]:.3f}" for c in states]]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    from src.experiments import E4_PAIRS
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="paper/tables/table4_e4")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    df = gap_table(Path(a.outputs), E4_PAIRS, load_train_wide(Path(a.data) / "train.csv"), a.n_boot)
    if df.empty:
        raise SystemExit("no finished E4 runs with S1 counterparts")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".tex").write_text(to_latex(df))
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
