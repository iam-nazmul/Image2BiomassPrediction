"""Fixed evaluation splits (SPEC.md §4.3).

    python -m src.splits data/train.csv data/splits/

S1: 5-fold StratifiedGroupKFold, groups = State + Sampling_Date, stratified on Dry_Total_g deciles.
S2: leave-one-state-out.
S3: leave-site-out is not built: the data has no site column (SPEC.md §4.3).
Files have columns image_id, fold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import load_train_wide

SEED = 42
N_FOLDS = 5


def s1_groups(wide: pd.DataFrame) -> pd.Series:
    return wide["State"].astype(str) + "_" + wide["Sampling_Date"].astype(str)


def make_s1(wide: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.DataFrame:
    groups = s1_groups(wide)
    n_bins = min(10, max(2, len(wide) // (2 * n_folds)))
    bins = pd.qcut(wide["Dry_Total_g"].rank(method="first"), q=n_bins, labels=False)
    folds = pd.Series(-1, index=wide.index)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(sgkf.split(wide, bins, groups=groups)):
        folds.iloc[val] = k
    out = pd.DataFrame({"image_id": wide["image_id"], "fold": folds.astype(int)})
    check_no_group_leak(out, groups)
    return out


def make_s2(wide: pd.DataFrame) -> pd.DataFrame:
    states = sorted(wide["State"].astype(str).unique())
    fold = wide["State"].astype(str).map({s: i for i, s in enumerate(states)})
    return pd.DataFrame({"image_id": wide["image_id"], "fold": fold.astype(int)})


def check_no_group_leak(folds: pd.DataFrame, groups: pd.Series) -> None:
    per_group = pd.DataFrame({"g": groups.to_numpy(), "f": folds["fold"].to_numpy()}).groupby("g")["f"].nunique()
    if (per_group > 1).any():
        raise RuntimeError(f"{int((per_group > 1).sum())} groups appear in more than one fold")
    if (folds["fold"] < 0).any():
        raise RuntimeError("some images were not assigned a fold")


def load_folds(path: str | Path, wide: pd.DataFrame) -> pd.Series:
    """Fold per row of `wide` (aligned on image_id). Errors if any image is missing."""
    f = pd.read_csv(path).set_index("image_id")["fold"]
    folds = wide["image_id"].map(f)
    if folds.isna().any():
        raise ValueError(f"{int(folds.isna().sum())} images missing from {path}")
    return folds.astype(int)


def main(train_csv: str, out_dir: str) -> None:
    wide = load_train_wide(train_csv)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s1 = make_s1(wide)
    s1.to_csv(out / "s1_groupkfold.csv", index=False)
    s2 = make_s2(wide)
    s2.to_csv(out / "s2_loso.csv", index=False)
    summ = wide.assign(fold=s1["fold"], group=s1_groups(wide)).groupby("fold").agg(
        images=("image_id", "size"), groups=("group", "nunique"), mean_total_g=("Dry_Total_g", "mean"))
    print("S1 per fold:\n" + summ.round(1).to_string())
    print("S2 states: " + ", ".join(f"{s}={n}" for s, n in wide["State"].value_counts().sort_index().items()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
