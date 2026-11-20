"""Submission validation (same rules as .claude/skills/kaggle-submit/scripts/check_submission.py).

    python -m src.check_submission submission.csv data/test.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.constants import TARGETS

TOL_G = 0.5


def check(sub: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    errs = []
    if list(sub.columns) != ["sample_id", "target"]:
        return [f"columns are {list(sub.columns)}, expected ['sample_id', 'target']"]
    if sub["sample_id"].duplicated().any():
        errs.append(f"{int(sub['sample_id'].duplicated().sum())} duplicate sample_id")
    missing = set(test["sample_id"]) - set(sub["sample_id"])
    extra = set(sub["sample_id"]) - set(test["sample_id"])
    if missing:
        errs.append(f"{len(missing)} test sample_id missing")
    if extra:
        errs.append(f"{len(extra)} unknown sample_id")
    v = sub["target"].to_numpy(float)
    if not np.isfinite(v).all():
        errs.append(f"{int((~np.isfinite(v)).sum())} NaN/inf values")
    if (v < 0).any():
        errs.append(f"{int((v < 0).sum())} negative values")
    parts = sub["sample_id"].str.split("__", n=1, expand=True)
    w = sub.assign(image_id=parts[0], t=parts[1]).pivot_table(index="image_id", columns="t", values="target")
    if set(TARGETS) <= set(w.columns):
        bad = ((w["GDM_g"] - w["Dry_Green_g"] - w["Dry_Clover_g"]).abs() > TOL_G) | \
              ((w["Dry_Total_g"] - w["GDM_g"] - w["Dry_Dead_g"]).abs() > TOL_G)
        if bad.any():
            errs.append(f"hierarchy broken for {int(bad.sum())} images")
    return errs


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    problems = check(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]))
    print("\n".join(problems) or "OK, ready to submit")
    sys.exit(1 if problems else 0)
