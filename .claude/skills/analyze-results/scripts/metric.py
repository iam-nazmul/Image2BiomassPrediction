"""Reference metric for CSIRO Image2Biomass (SPEC.md §4.1–4.2).

Primary score: sum_i w_i * R2_i, with R2 computed on log1p(grams) per target.
[VERIFY] Confirm against the Kaggle Evaluation tab. If Kaggle computes one R2 over
all rows pooled with per-row weights instead, add that variant here and use it.

Usage as a CLI on an OOF file (columns <target>_true / <target>_pred in grams):
    python metric.py outputs/E1/cfg/oof_seed0.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
WEIGHTS = {"Dry_Green_g": 0.1, "Dry_Dead_g": 0.1, "Dry_Clover_g": 0.1, "GDM_g": 0.2, "Dry_Total_g": 0.5}
G_TO_KG_HA = 1000 / 21  # grams per 0.21 m^2 quadrat (70 x 30 cm) -> kg DM/ha


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def weighted_log_r2(true: pd.DataFrame, pred: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """true/pred: wide frames with one column per target, values in grams."""
    per = {}
    for t in TARGETS:
        yp = np.clip(pred[t].to_numpy(float), 0, None)
        per[t] = r2(np.log1p(true[t].to_numpy(float)), np.log1p(yp))
    return float(sum(WEIGHTS[t] * per[t] for t in TARGETS)), per


def secondary_metrics(true: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        y, p = true[t].to_numpy(float), np.clip(pred[t].to_numpy(float), 0, None)
        rows.append({
            "target": t,
            "r2_log": r2(np.log1p(y), np.log1p(p)),
            "r2_grams": r2(y, p),
            "rmse_g": float(np.sqrt(np.mean((y - p) ** 2))),
            "mae_g": float(np.mean(np.abs(y - p))),
            "rmse_kg_ha": float(np.sqrt(np.mean((y - p) ** 2)) * G_TO_KG_HA),
            "mae_kg_ha": float(np.mean(np.abs(y - p)) * G_TO_KG_HA),
        })
    return pd.DataFrame(rows)


def constraint_violation_rate(pred: pd.DataFrame, tol_g: float = 0.5) -> float:
    """Share of images where predicted GDM/Total disagree with their parts by > tol_g grams."""
    gdm_err = (pred["GDM_g"] - pred["Dry_Green_g"] - pred["Dry_Clover_g"]).abs()
    tot_err = (pred["Dry_Total_g"] - pred["GDM_g"] - pred["Dry_Dead_g"]).abs()
    return float(((gdm_err > tol_g) | (tot_err > tol_g)).mean())


def split_oof(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    true = oof[[f"{t}_true" for t in TARGETS]].set_axis(TARGETS, axis=1)
    pred = oof[[f"{t}_pred" for t in TARGETS]].set_axis(TARGETS, axis=1)
    return true, pred


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    true, pred = split_oof(pd.read_csv(sys.argv[1]))
    score, per = weighted_log_r2(true, pred)
    print(f"weighted_log_r2 = {score:.4f}")
    print(secondary_metrics(true, pred).round(4).to_string(index=False))
    print(f"constraint_violation_rate = {constraint_violation_rate(pred):.3f}")
