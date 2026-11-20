"""Statistics for comparing experiments (SPEC.md §4.4).

Commands:
    python stats.py summary  <fold_scores.csv>
    python stats.py bootstrap <oof_seed0.csv> [--n 1000]
    python stats.py compare  <fold_scores_A.csv> <fold_scores_B.csv> [<fold_scores_C.csv> ...]

fold_scores.csv columns: seed, fold, score (+ optional per-target columns).
`compare` treats the first file as the baseline and Holm-corrects over the others.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from metric import split_oof, weighted_log_r2


def summary(fs: pd.DataFrame) -> str:
    return f"{fs['score'].mean():.4f} ± {fs['score'].std(ddof=1):.4f} (n={len(fs)})"


def bootstrap_ci(oof: pd.DataFrame, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    true, pred = split_oof(oof)
    point, _ = weighted_log_r2(true, pred)
    idx = np.arange(len(oof))
    stats = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        stats.append(weighted_log_r2(true.iloc[s], pred.iloc[s])[0])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def paired(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """Mean difference (b - a) and Wilcoxon p over matched (seed, fold) pairs."""
    m = a.merge(b, on=["seed", "fold"], suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("fold_scores files do not cover the same (seed, fold) pairs")
    d = m["score_b"] - m["score_a"]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return float(d.mean()), float(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("file")
    b = sub.add_parser("bootstrap"); b.add_argument("file"); b.add_argument("--n", type=int, default=1000)
    c = sub.add_parser("compare"); c.add_argument("files", nargs="+")
    a = ap.parse_args()

    if a.cmd == "summary":
        print(summary(pd.read_csv(a.file)))
    elif a.cmd == "bootstrap":
        pt, lo, hi = bootstrap_ci(pd.read_csv(a.file), n=a.n)
        print(f"{pt:.4f} [95% CI {lo:.4f}, {hi:.4f}]")
    else:
        if len(a.files) < 2:
            ap.error("compare needs a baseline and at least one other file")
        base = pd.read_csv(a.files[0])
        print(f"baseline {Path(a.files[0]).parent.name}: {summary(base)}")
        res = [(f, *paired(base, pd.read_csv(f))) for f in a.files[1:]]
        adj = holm([r[2] for r in res])
        for (f, diff, p), pa in zip(res, adj):
            verdict = "significant" if pa < 0.05 else "no significant difference"
            print(f"{Path(f).parent.name}: diff={diff:+.4f}  p={p:.4g}  p_holm={pa:.4g}  -> {verdict}")


if __name__ == "__main__":
    main()
