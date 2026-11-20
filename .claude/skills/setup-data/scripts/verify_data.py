"""Check the downloaded Kaggle data against SPEC.md §3 and print a report.

    python verify_data.py data/

Exits non-zero if a hard check fails (missing file, wrong targets, missing images).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
EXPECTED_TRAIN_COLS = ["sample_id", "image_path", "Sampling_Date", "State", "Species",
                       "Pre_GSHH_NDVI", "Height_Ave_cm", "target_name", "target"]
EXPECTED_TEST_COLS = ["sample_id", "image_path", "target_name"]


def main(root: Path) -> int:
    fails: list[str] = []

    def check(ok: bool, msg: str, hard: bool = True) -> None:
        print(("OK   " if ok else ("FAIL " if hard else "WARN ")) + msg)
        if not ok and hard:
            fails.append(msg)

    for f in ["train.csv", "test.csv", "sample_submission.csv"]:
        check((root / f).exists(), f"{f} exists")
    if fails:
        return 1

    tr, te = pd.read_csv(root / "train.csv"), pd.read_csv(root / "test.csv")
    sub = pd.read_csv(root / "sample_submission.csv")
    check(list(tr.columns) == EXPECTED_TRAIN_COLS, f"train columns: {list(tr.columns)}", hard=False)
    check(list(te.columns) == EXPECTED_TEST_COLS, f"test columns: {list(te.columns)}", hard=False)
    check(list(sub.columns) == ["sample_id", "target"], f"submission columns: {list(sub.columns)}", hard=False)

    if "target_name" in tr:
        check(sorted(tr["target_name"].unique()) == sorted(TARGETS),
              f"target names: {sorted(tr['target_name'].unique())}")
    if "sample_id" in tr:
        pat_ok = tr["sample_id"].str.match(r"^.+__(" + "|".join(TARGETS) + r")$").all()
        check(bool(pat_ok), "sample_id = <image_id>__<target_name>", hard=False)

    n_img = tr["image_path"].nunique()
    check(len(tr) == 5 * n_img, f"train rows {len(tr)} = 5 x {n_img} images")
    print(f"INFO test rows {len(te)}, test images {te['image_path'].nunique()}")

    wide = tr.pivot_table(index="image_path", columns="target_name", values="target")
    e_gdm = (wide["GDM_g"] - wide["Dry_Green_g"] - wide["Dry_Clover_g"]).abs()
    e_tot = (wide["Dry_Total_g"] - wide["GDM_g"] - wide["Dry_Dead_g"]).abs()
    print(f"INFO GDM constraint: max |err| {e_gdm.max():.3f} g, rows > 0.5 g: {(e_gdm > 0.5).sum()}")
    print(f"INFO Total constraint: max |err| {e_tot.max():.3f} g, rows > 0.5 g: {(e_tot > 0.5).sum()}")
    print("INFO zero-rate per target:\n" + (wide[TARGETS] == 0).mean().round(3).to_string())
    print("INFO target summary (g):\n" + wide[TARGETS].describe().round(2).to_string())

    meta_in_test = [c for c in ["State", "Species", "Pre_GSHH_NDVI", "Height_Ave_cm"] if c in te]
    check(not meta_in_test, f"test has no metadata (found: {meta_in_test})", hard=False)

    paths = pd.concat([tr["image_path"], te["image_path"]]).unique()
    missing = [p for p in paths if not (root / p).exists()]
    check(not missing, f"all {len(paths)} images exist (missing {len(missing)})")

    try:
        from PIL import Image
        sizes = pd.Series([Image.open(root / p).size for p in paths[:50] if (root / p).exists()])
        print("INFO image sizes (first 50):\n" + sizes.value_counts().to_string())
    except ImportError:
        print("WARN Pillow not installed; skipped image size check")

    print(f"\n{len(fails)} hard failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
