"""Gradient saliency for a fine-tuned checkpoint (E5, RQ5): which pixels drive a predicted target.

    python -m src.analysis.saliency outputs/E1/ft_dinov2_b --images ID1 ID2 --target Dry_Dead_g \
        [--fold 0 --seed 0] --out paper/figures/e5_saliency_dead.pdf

SmoothGrad-style |input x gradient| of log1p(prediction) w.r.t. the input tiles, averaged over a few
noisy copies, works for any backbone (CNN or ViT). Uses the checkpoint of the fold in which the image
was held out, so the map explains an out-of-fold prediction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.constants import TARGETS  # noqa: E402
from src.data import load_train_wide  # noqa: E402
from src.imaging import load_rgb, tile_image, to_tensor  # noqa: E402
from src.train import build_model  # noqa: E402


def saliency(model, x: torch.Tensor, target_idx: int, n: int = 8, sigma: float = 0.1) -> np.ndarray:
    """x [1, T, 3, S, S] -> map [T, S, S] in [0, 1]."""
    model.eval()
    acc = torch.zeros_like(x)
    for _ in range(n):
        xi = (x + sigma * torch.randn_like(x)).requires_grad_(True)
        model(xi)["log"][0, target_idx].backward()
        acc += (xi.grad * xi).abs().detach()
    m = acc.mean(2)[0].cpu().numpy()  # [T, S, S]
    return m / (m.max() + 1e-12)


def load_fold_model(run_dir: Path, fold: int, seed: int):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg["model"]["pretrained"] = False
    ckpt = torch.load(run_dir / "ckpt" / f"seed{seed}_fold{fold}.pt", map_location="cpu")
    model = build_model(cfg, [1.0, 1.0, 1.0])
    model.load_state_dict(ckpt, strict=False)
    return model, cfg


def figure(run_dir: Path, image_ids: list[str], target: str, data: Path, out: Path, seed: int = 0) -> Path:
    wide = load_train_wide(data / "train.csv").set_index("image_id")
    oof = pd.read_csv(run_dir / f"oof_seed{seed}.csv").set_index("image_id")
    t_idx = TARGETS.index(target)
    fig, axes = plt.subplots(len(image_ids), 2, figsize=(8, 2.3 * len(image_ids)), squeeze=False)
    for row, iid in zip(axes, image_ids):
        fold = int(oof.loc[iid, "fold"])
        model, cfg = load_fold_model(run_dir, fold, seed)
        size = model.data_cfg["input_size"][-1]
        mode = "tiles" if cfg["data"]["input_mode"] == "tiles" else "whole"
        img = load_rgb(data / wide.loc[iid, "image_path"])
        tiles = tile_image(img, mode, size)
        x = to_tensor(tiles, model.data_cfg["mean"], model.data_cfg["std"])[None]
        sal = saliency(model, x, t_idx)
        row[0].imshow(np.concatenate(tiles, 1))
        row[1].imshow(np.concatenate(tiles, 1))
        row[1].imshow(np.concatenate(list(sal), 1), cmap="magma", alpha=0.55)
        true, pred = oof.loc[iid, f"{target}_true"], oof.loc[iid, f"{target}_pred"]
        row[0].set_title(f"{iid}  true {true:.1f} g, pred {pred:.1f} g (fold {fold})", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--worst-csv", help="take the k worst images for --target from an errors.py *_worst.csv")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--target", default="Dry_Dead_g", choices=TARGETS)
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    images = a.images
    if a.worst_csv:
        w = pd.read_csv(a.worst_csv)
        images = w.loc[w["target"] == a.target.replace("Dry_", "").replace("_g", ""), "image_id"].head(a.k).tolist()
    if not images:
        ap.error("give --images or --worst-csv")
    print(figure(Path(a.run_dir), images, a.target, Path(a.data), Path(a.out), a.seed))


if __name__ == "__main__":
    main()
