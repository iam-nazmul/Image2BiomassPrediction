"""Build the fixed evaluation splits (SPEC.md §4.3) from train.csv.

    python make_splits.py data/train.csv data/splits/

Writes:
    s1_groupkfold.csv  5-fold StratifiedGroupKFold, groups = State + Sampling_Date,
                       stratified on Dry_Total_g quantile bins, seed 42
    s2_loso.csv        leave-one-state-out
Each file has columns: image_id, fold. S3 (leave-site-out) is not built here because
the data has no site column; see SPEC.md §4.3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5


def to_wide(train: pd.DataFrame) -> pd.DataFrame:
    meta = ["image_path", "Sampling_Date", "State", "Species", "Pre_GSHH_NDVI", "Height_Ave_cm"]
    wide = train.pivot_table(index=meta, columns="target_name", values="target").reset_index()
    wide["image_id"] = train.groupby("image_path")["sample_id"].first().str.split("__").str[0] \
        .reindex(wide["image_path"]).to_numpy()
    return wide


def check_groups(df: pd.DataFrame, group_col: str) -> None:
    per_group = df.groupby(group_col)["fold"].nunique()
    bad = per_group[per_group > 1]
    if len(bad):
        raise SystemExit(f"Leak: {len(bad)} groups appear in more than one fold")


def main(train_csv: Path, out_dir: Path) -> None:
    wide = to_wide(pd.read_csv(train_csv))
    out_dir.mkdir(parents=True, exist_ok=True)

    # S1
    wide["group"] = wide["State"].astype(str) + "_" + wide["Sampling_Date"].astype(str)
    bins = pd.qcut(wide["Dry_Total_g"], q=10, labels=False, duplicates="drop")
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    wide["fold"] = -1
    for k, (_, val) in enumerate(sgkf.split(wide, bins, groups=wide["group"])):
        wide.loc[wide.index[val], "fold"] = k
    check_groups(wide, "group")
    wide[["image_id", "fold"]].to_csv(out_dir / "s1_groupkfold.csv", index=False)
    print("S1 per fold:\n" + wide.groupby("fold").agg(
        images=("image_id", "size"), groups=("group", "nunique"),
        mean_total_g=("Dry_Total_g", "mean")).round(1).to_string())

    # S2
    states = sorted(wide["State"].unique())
    wide["fold"] = wide["State"].map({s: i for i, s in enumerate(states)})
    wide[["image_id", "fold"]].to_csv(out_dir / "s2_loso.csv", index=False)
    print("\nS2 folds: " + ", ".join(f"{i}={s} ({(wide['State'] == s).sum()} imgs)"
                                     for i, s in enumerate(states)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
