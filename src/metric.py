"""Competition metric and secondary metrics (SPEC.md §4.1-4.2).

Primary score: sum_i w_i * R2_i, R2 computed per target on log1p(grams).
[VERIFY] against the Kaggle Evaluation tab (per-target vs pooled R2).

CLI:  python -m src.metric outputs/<exp>/<cfg>/oof_seed0.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.constants import G_TO_KG_HA, TARGETS, WEIGHTS


def r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def weighted_log_r2(true: pd.DataFrame, pred: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """true/pred: wide frames with one column per target, values in grams."""
    per = {}
    for t in TARGETS:
        yp = np.clip(np.asarray(pred[t], float), 0, None)
        per[t] = r2(np.log1p(np.asarray(true[t], float)), np.log1p(yp))
    return float(sum(WEIGHTS[t] * per[t] for t in TARGETS)), per


def secondary_metrics(true: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        y = np.asarray(true[t], float)
        p = np.clip(np.asarray(pred[t], float), 0, None)
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        mae = float(np.mean(np.abs(y - p)))
        rows.append({"target": t, "r2_log": r2(np.log1p(y), np.log1p(p)), "r2_grams": r2(y, p),
                     "rmse_g": rmse, "mae_g": mae,
                     "rmse_kg_ha": rmse * G_TO_KG_HA, "mae_kg_ha": mae * G_TO_KG_HA})
    return pd.DataFrame(rows)


def constraint_violation_rate(pred: pd.DataFrame, tol_g: float = 0.5) -> float:
    gdm_err = (pred["GDM_g"] - pred["Dry_Green_g"] - pred["Dry_Clover_g"]).abs()
    tot_err = (pred["Dry_Total_g"] - pred["GDM_g"] - pred["Dry_Dead_g"]).abs()
    return float(((gdm_err > tol_g) | (tot_err > tol_g)).mean())


def split_oof(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    true = oof[[f"{t}_true" for t in TARGETS]].set_axis(TARGETS, axis=1)
    pred = oof[[f"{t}_pred" for t in TARGETS]].set_axis(TARGETS, axis=1)
    return true, pred


def main(path: str) -> None:
    true, pred = split_oof(pd.read_csv(path))
    score, _ = weighted_log_r2(true, pred)
    print(f"weighted_log_r2 = {score:.4f}")
    print(secondary_metrics(true, pred).round(4).to_string(index=False))
    print(f"constraint_violation_rate = {constraint_violation_rate(pred):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
