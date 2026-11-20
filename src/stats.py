"""Statistics for comparing experiments (SPEC.md §4.4).

    python -m src.stats summary   <fold_scores.csv>
    python -m src.stats bootstrap <oof_seed0.csv> [--n 1000]
    python -m src.stats compare   <runA_dir> <runB_dir> [<runC_dir> ...]

`compare` uses the first run as baseline. For each other run it reports:
  - paired bootstrap CI of the score difference on pooled OOF predictions (images resampled jointly)
  - Wilcoxon signed-rank over matched (seed, fold) scores
and Holm-corrects the bootstrap p-values across runs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.metric import split_oof, weighted_log_r2


def summary(fs: pd.DataFrame) -> tuple[float, float, int]:
    return float(fs["score"].mean()), float(fs["score"].std(ddof=1)) if len(fs) > 1 else 0.0, len(fs)


def fmt_summary(fs: pd.DataFrame) -> str:
    m, s, n = summary(fs)
    return f"{m:.4f} ± {s:.4f} (n={n})"


def bootstrap_ci(oof: pd.DataFrame, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    true, pred = split_oof(oof)
    point, _ = weighted_log_r2(true, pred)
    stats = []
    for _ in range(n):
        s = rng.integers(0, len(oof), len(oof))
        stats.append(weighted_log_r2(true.iloc[s], pred.iloc[s])[0])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def paired_bootstrap(oof_a: pd.DataFrame, oof_b: pd.DataFrame, n: int = 1000, seed: int = 0):
    """Difference score(B) - score(A) on the same images. Returns (diff, lo, hi, p_two_sided)."""
    m = oof_a.merge(oof_b, on="image_id", suffixes=("", "_b"))
    if len(m) != len(oof_a):
        raise ValueError("OOF files do not cover the same images")
    ta, pa = split_oof(m)
    pb = m[[c + "_b" for c in pa.columns.map(lambda t: f"{t}_pred")]].set_axis(pa.columns, axis=1)
    point = weighted_log_r2(ta, pb)[0] - weighted_log_r2(ta, pa)[0]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        s = rng.integers(0, len(m), len(m))
        diffs.append(weighted_log_r2(ta.iloc[s], pb.iloc[s])[0] - weighted_log_r2(ta.iloc[s], pa.iloc[s])[0])
    diffs = np.asarray(diffs)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(point), float(lo), float(hi), float(min(max(p, 1 / n), 1.0))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def paired_wilcoxon(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    m = a.merge(b, on=["seed", "fold"], suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("fold_scores files do not cover the same (seed, fold) pairs")
    d = m["score_b"] - m["score_a"]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return float(d.mean()), float(p)


def load_run(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """fold_scores and seed-averaged OOF predictions of a run directory."""
    fs = pd.read_csv(run_dir / "fold_scores.csv")
    oofs = [pd.read_csv(p) for p in sorted(run_dir.glob("oof_seed*.csv"))]
    if not oofs:
        raise FileNotFoundError(f"no oof_seed*.csv in {run_dir}")
    oof = pd.concat(oofs).groupby("image_id", as_index=False).mean(numeric_only=True)
    return fs, oof


def compare(run_dirs: list[Path], n: int = 1000) -> pd.DataFrame:
    base_fs, base_oof = load_run(run_dirs[0])
    rows = []
    for d in run_dirs[1:]:
        fs, oof = load_run(d)
        diff, lo, hi, p = paired_bootstrap(base_oof, oof, n=n)
        _, pw = paired_wilcoxon(base_fs, fs) if set(fs["seed"]) == set(base_fs["seed"]) else (np.nan, np.nan)
        rows.append({"run": d.name, "diff": diff, "ci_lo": lo, "ci_hi": hi, "p_boot": p, "p_wilcoxon": pw})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_boot"].tolist())
        out["significant"] = out["p_holm"] < 0.05
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("file")
    b = sub.add_parser("bootstrap"); b.add_argument("file"); b.add_argument("--n", type=int, default=1000)
    c = sub.add_parser("compare"); c.add_argument("dirs", nargs="+"); c.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "summary":
        print(fmt_summary(pd.read_csv(a.file)))
    elif a.cmd == "bootstrap":
        pt, lo, hi = bootstrap_ci(pd.read_csv(a.file), n=a.n)
        print(f"{pt:.4f} [95% CI {lo:.4f}, {hi:.4f}]")
    else:
        if len(a.dirs) < 2:
            ap.error("compare needs a baseline run and at least one other run")
        print(compare([Path(d) for d in a.dirs], n=a.n).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
