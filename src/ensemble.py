"""E6 ensemble evaluated out-of-fold (SPEC.md §6).

    python -m src.ensemble --members E1/ft_dinov2_b E1/ft_dinov3_b E1/frozen_dinov2_b_ridge --name ens_main

Combination rule (fixed, no weights fit on the evaluation data): mean of log1p(component grams)
across members (seed-averaged OOF), then expm1 and derive GDM/Total -> constraints hold exactly.
An optional nested variant fits non-negative member weights on the other folds only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.constants import COMPONENTS, TARGETS
from src.data import derive_hierarchy
from src.run_io import make_run_dir, oof_frame, save_provenance, write_results
from src.stats import fmt_summary, load_run


def member_oofs(outputs: Path, members: list[str]) -> list[pd.DataFrame]:
    oofs = [load_run(outputs / m)[1].sort_values("image_id").reset_index(drop=True) for m in members]
    ids = oofs[0]["image_id"]
    for m, o in zip(members, oofs):
        if not o["image_id"].equals(ids):
            raise ValueError(f"{m} does not cover the same images as {members[0]}")
        if not (o["fold"] == oofs[0]["fold"]).all():
            raise ValueError(f"{m} uses a different split than {members[0]}")
    return oofs


def combine(comp_logs: np.ndarray, weights: np.ndarray | None = None) -> pd.DataFrame:
    """comp_logs [M, N, 3] log1p component grams -> 5-target grams [N, 5]."""
    w = np.full(len(comp_logs), 1 / len(comp_logs)) if weights is None else weights / weights.sum()
    comp = np.expm1(np.tensordot(w, comp_logs, axes=1)).clip(0)
    return derive_hierarchy(pd.DataFrame(comp, columns=COMPONENTS))


def comp_logs_of(oofs: list[pd.DataFrame]) -> np.ndarray:
    return np.stack([np.log1p(o[[f"{c}_pred" for c in COMPONENTS]].to_numpy()) for o in oofs])


def nested_weights(comp_logs: np.ndarray, y_log: np.ndarray, folds: np.ndarray, k: int) -> np.ndarray:
    tr = folds != k
    A = comp_logs[:, tr].reshape(len(comp_logs), -1).T
    w, _ = nnls(A, y_log[tr].reshape(-1))
    return w if w.sum() > 0 else np.ones(len(comp_logs))


def ensemble_oof(oofs: list[pd.DataFrame], nested: bool = False) -> pd.DataFrame:
    base = oofs[0]
    true = base[[f"{t}_true" for t in TARGETS]].set_axis(TARGETS, axis=1)
    cl = comp_logs_of(oofs)
    if not nested:
        pred = combine(cl)
    else:
        y_log = np.log1p(base[[f"{c}_true" for c in COMPONENTS]].to_numpy())
        folds = base["fold"].to_numpy()
        pred = pd.DataFrame(np.zeros((len(base), 5)), columns=TARGETS)
        for k in np.unique(folds):
            va = folds == k
            pred.loc[va] = combine(cl[:, va], nested_weights(cl, y_log, folds, k)).to_numpy()
    return oof_frame(base["image_id"], base["fold"], true, pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--name", default="ens_main")
    ap.add_argument("--nested", action="store_true", help="fold-nested NNLS member weights")
    ap.add_argument("--outputs", default="outputs")
    a = ap.parse_args()
    oofs = member_oofs(Path(a.outputs), a.members)
    run_dir = make_run_dir("E6", a.name, a.outputs)
    save_provenance(run_dir, {"kind": "ensemble", "members": a.members, "nested": a.nested})
    fs = write_results(run_dir, {0: ensemble_oof(oofs, a.nested)})
    print(f"E6/{a.name}: {fmt_summary(fs)}")


if __name__ == "__main__":
    main()
