"""Validate a submission file before it is sent to Kaggle.

    python check_submission.py submission.csv data/test.csv

Checks: columns, one row per test sample_id, no NaN/inf/negative values,
and the biomass hierarchy (GDM = Green + Clover, Total = GDM + Dead) per image.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

TOL_G = 0.5


def main(sub_path: str, test_path: str) -> int:
    sub, test = pd.read_csv(sub_path), pd.read_csv(test_path)
    errs: list[str] = []

    if list(sub.columns) != ["sample_id", "target"]:
        errs.append(f"columns are {list(sub.columns)}, expected ['sample_id', 'target']")
    else:
        if sub["sample_id"].duplicated().any():
            errs.append(f"{sub['sample_id'].duplicated().sum()} duplicate sample_id")
        missing = set(test["sample_id"]) - set(sub["sample_id"])
        extra = set(sub["sample_id"]) - set(test["sample_id"])
        if missing:
            errs.append(f"{len(missing)} test sample_id missing, e.g. {sorted(missing)[:3]}")
        if extra:
            errs.append(f"{len(extra)} unknown sample_id, e.g. {sorted(extra)[:3]}")
        v = sub["target"].to_numpy(float)
        if not np.isfinite(v).all():
            errs.append(f"{(~np.isfinite(v)).sum()} NaN/inf values")
        if (v < 0).any():
            errs.append(f"{(v < 0).sum()} negative values")

        parts = sub["sample_id"].str.split("__", n=1, expand=True)
        w = sub.assign(image_id=parts[0], t=parts[1]).pivot(index="image_id", columns="t", values="target")
        need = {"Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g", "GDM_g", "Dry_Total_g"}
        if need <= set(w.columns):
            bad_gdm = ((w["GDM_g"] - w["Dry_Green_g"] - w["Dry_Clover_g"]).abs() > TOL_G).sum()
            bad_tot = ((w["Dry_Total_g"] - w["GDM_g"] - w["Dry_Dead_g"]).abs() > TOL_G).sum()
            if bad_gdm or bad_tot:
                errs.append(f"hierarchy broken: GDM {bad_gdm} images, Total {bad_tot} images")

    print(f"{len(sub)} rows, {len(test)} test rows")
    for e in errs:
        print("FAIL", e)
    print("OK, ready to submit" if not errs else f"{len(errs)} problem(s), do not submit")
    return 1 if errs else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
