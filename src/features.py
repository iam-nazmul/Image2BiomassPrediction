"""Hand-crafted colour/texture features for baseline B1 (SPEC.md §5.1).

    python -m src.features data/ outputs/features/handcrafted.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data import load_test_images, load_train_wide

SIZE = (512, 256)  # (w, h): keeps the 2:1 quadrat aspect


def _stats(prefix: str, x: np.ndarray) -> dict[str, float]:
    p10, p50, p90 = np.percentile(x, [10, 50, 90])
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_std": float(x.std()),
            f"{prefix}_p10": float(p10), f"{prefix}_p50": float(p50), f"{prefix}_p90": float(p90)}


def image_features(path: str | Path) -> dict[str, float]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if bgr.shape[0] > bgr.shape[1]:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    bgr = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA)
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0] / 180.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    exg = 2 * g - r - b
    vari = np.clip((g - r) / (g + r - b + 1e-3), -1, 1)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sob = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))

    f: dict[str, float] = {}
    for name, ch in [("r", r), ("g", g), ("b", b), ("h", h), ("s", s), ("v", v), ("exg", exg), ("vari", vari)]:
        f.update(_stats(name, ch))
    f["green_frac_05"] = float((exg > 0.05).mean())
    f["green_frac_10"] = float((exg > 0.10).mean())
    brownish = (h > 0.03) & (h < 0.17) & (s > 0.15) & (exg < 0.02)
    f["brown_frac"] = float(brownish.mean())
    f["dark_frac"] = float((v < 0.2).mean())
    hist, _ = np.histogram(h, bins=12, range=(0, 1), weights=s)
    f.update({f"hue_hist_{i}": float(x) for i, x in enumerate(hist / max(hist.sum(), 1e-6))})
    f["lap_var"] = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    f.update(_stats("sobel", sob))
    return f


def extract(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    rows = [{"image_id": iid, **image_features(root / p)} for iid, p in zip(df["image_id"], df["image_path"])]
    return pd.DataFrame(rows)


def main(data_dir: str, out_csv: str) -> None:
    root = Path(data_dir)
    imgs = pd.concat([load_train_wide(root / "train.csv")[["image_id", "image_path"]],
                      load_test_images(root / "test.csv")])
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    extract(imgs, root).to_csv(out, index=False)
    print(f"{len(imgs)} images -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
