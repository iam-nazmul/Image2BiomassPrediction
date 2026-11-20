"""Data loading: long->wide pivot, hierarchy helpers, submission writer, image dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import COMPONENTS, META_CAT, META_COLS, META_NUM, TARGETS


def image_id_from_sample(sample_id: pd.Series) -> pd.Series:
    return sample_id.str.split("__", n=1).str[0]


def load_train_wide(train_csv: str | Path) -> pd.DataFrame:
    """One row per image: image_id, image_path, metadata, 5 targets (grams)."""
    long = pd.read_csv(train_csv)
    long["image_id"] = image_id_from_sample(long["sample_id"])
    meta = [c for c in META_COLS if c in long.columns]
    keys = ["image_id", "image_path", *meta]
    info = long[keys].drop_duplicates()
    if info["image_id"].duplicated().any():
        raise ValueError("an image_id has inconsistent metadata across its target rows")
    targets = long.pivot(index="image_id", columns="target_name", values="target")
    missing = [t for t in TARGETS if t not in targets.columns]
    if missing:
        raise ValueError(f"train.csv is missing targets {missing}")
    wide = info.merge(targets[TARGETS].reset_index(), on="image_id", how="left")
    return wide.sort_values("image_id").reset_index(drop=True)


def load_test_images(test_csv: str | Path) -> pd.DataFrame:
    long = pd.read_csv(test_csv)
    long["image_id"] = image_id_from_sample(long["sample_id"])
    return long[["image_id", "image_path"]].drop_duplicates().sort_values("image_id").reset_index(drop=True)


def derive_hierarchy(comp: pd.DataFrame) -> pd.DataFrame:
    """Green, Clover, Dead (grams, >= 0) -> all 5 targets, constraints exact."""
    out = comp[COMPONENTS].clip(lower=0).copy()
    out["GDM_g"] = out["Dry_Green_g"] + out["Dry_Clover_g"]
    out["Dry_Total_g"] = out["GDM_g"] + out["Dry_Dead_g"]
    return out[TARGETS]


def to_submission(pred_wide: pd.DataFrame, test_csv: str | Path) -> pd.DataFrame:
    """pred_wide: image_id + 5 target columns (grams). Returns sample_id, target in test.csv order."""
    test = pd.read_csv(test_csv)
    test["image_id"] = image_id_from_sample(test["sample_id"])
    long = pred_wide.melt(id_vars="image_id", value_vars=TARGETS, var_name="target_name", value_name="target")
    sub = test.merge(long, on=["image_id", "target_name"], how="left")
    if sub["target"].isna().any():
        raise ValueError(f"{sub['target'].isna().sum()} test rows have no prediction")
    sub["target"] = sub["target"].clip(lower=0)
    return sub[["sample_id", "target"]]


def meta_encoders(wide: pd.DataFrame) -> dict:
    """Category vocabularies and numeric mean/std for auxiliary heads (fit on train only)."""
    enc = {"cat": {c: sorted(wide[c].astype(str).unique()) for c in META_CAT if c in wide},
           "num": {c: (float(wide[c].mean()), float(wide[c].std() or 1.0)) for c in META_NUM if c in wide}}
    return enc


def encode_meta(wide: pd.DataFrame, enc: dict) -> dict[str, np.ndarray]:
    out = {}
    for c, vocab in enc["cat"].items():
        idx = {v: i for i, v in enumerate(vocab)}
        out[c] = wide[c].astype(str).map(lambda v: idx.get(v, -1)).to_numpy(np.int64)
    for c, (mu, sd) in enc["num"].items():
        out[c] = ((wide[c].to_numpy(float) - mu) / sd).astype(np.float32)
    return out
