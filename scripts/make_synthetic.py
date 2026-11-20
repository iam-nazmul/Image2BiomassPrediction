"""Synthetic dataset in the Kaggle csiro-biomass format, for tests and dry runs.

    python scripts/make_synthetic.py data_synth/ [--n 80]

Images are 2:1 JPEGs whose green/brown pixel fractions loosely follow the targets,
so models can learn something. NOT real data: never report results from it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
STATES = ["NSW", "Tas", "Vic", "WA"]
SPECIES = ["Ryegrass", "Ryegrass_Clover", "Phalaris", "Fescue"]


def make(out: Path, n: int = 80, n_test: int = 3, size=(256, 128), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "test").mkdir(parents=True, exist_ok=True)
    rows, test_rows = [], []
    for i in range(n + n_test):
        iid = f"ID{100000 + i}"
        green = rng.gamma(2.0, 12.0)
        dead = rng.gamma(1.5, 8.0)
        clover = 0.0 if rng.random() < 0.4 else rng.gamma(1.2, 6.0)
        vals = dict(zip(TARGETS, [green, dead, clover, green + clover, green + clover + dead]))
        total = vals["Dry_Total_g"]
        w, h = size
        img = np.empty((h, w, 3), np.float32)
        img[:] = (110, 85, 60)  # soil
        cover = min(total / 120.0, 0.95)
        mask = rng.random((h, w)) < cover
        frac_green = (green + clover) / max(total, 1e-6)
        is_green = rng.random((h, w)) < frac_green
        img[mask & is_green] = (60, 140, 50)
        img[mask & ~is_green] = (170, 150, 90)
        img += rng.normal(0, 12, img.shape)
        is_test = i >= n
        rel = f"{'test' if is_test else 'train'}/{iid}.jpg"
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out / rel, quality=90)
        if is_test:
            test_rows += [[f"{iid}__{t}", rel, t] for t in TARGETS]
            continue
        st = STATES[i % len(STATES)]
        date = f"201{5 + i % 3}/{1 + (i // 4) % 12}/{1 + i % 5}"
        sp = SPECIES[i % len(SPECIES)]
        ndvi = float(np.clip(0.3 + 0.5 * frac_green * cover + rng.normal(0, 0.05), 0, 1))
        height = float(max(1.0, total / 10 + rng.normal(0, 1)))
        for t in TARGETS:
            rows.append([f"{iid}__{t}", rel, date, st, sp, ndvi, height, t, round(vals[t], 4)])
    cols = ["sample_id", "image_path", "Sampling_Date", "State", "Species",
            "Pre_GSHH_NDVI", "Height_Ave_cm", "target_name", "target"]
    pd.DataFrame(rows, columns=cols).to_csv(out / "train.csv", index=False)
    test = pd.DataFrame(test_rows, columns=["sample_id", "image_path", "target_name"])
    test.to_csv(out / "test.csv", index=False)
    test[["sample_id"]].assign(target=0.0).to_csv(out / "sample_submission.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=80)
    a = ap.parse_args()
    make(Path(a.out), n=a.n)
    print(f"synthetic data written to {a.out}")
