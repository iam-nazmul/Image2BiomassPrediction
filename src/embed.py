"""Frozen backbone embeddings for B3 / E1-frozen (SPEC.md §5.1).

    python -m src.embed --data data --backbone dinov2_b [--img-size 518] [--out outputs/embeddings]

Saves <out>/<backbone>.npz with:
  image_ids [N], tiles [N, T, D] (area-preserving tiles), whole [N, D] (full image squashed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.backbones import create_backbone, pick_device
from src.data import load_test_images, load_train_wide
from src.imaging import load_rgb, tile_image, to_tensor


@torch.no_grad()
def embed_images(paths: list[Path], backbone: str, img_size: int | None = None, pretrained: bool = True,
                 device: str | None = None, batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    dev = pick_device(device)
    model, cfg = create_backbone(backbone, pretrained=pretrained, img_size=img_size)
    model.eval().to(dev)
    size = cfg["input_size"][-1]
    mean, std = cfg["mean"], cfg["std"]
    tiles_out, whole_out = [], []
    for i in tqdm(range(0, len(paths), batch), desc=backbone, leave=False):
        imgs = [load_rgb(p) for p in paths[i:i + batch]]
        tl = [to_tensor(tile_image(im, "tiles", size), mean, std) for im in imgs]
        t_max = max(t.shape[0] for t in tl)
        if any(t.shape[0] != t_max for t in tl):
            raise ValueError("images in a batch have different tile counts; check aspect ratios")
        x = torch.stack(tl).to(dev)  # [B, T, 3, S, S]
        f = model(x.flatten(0, 1)).float().view(x.shape[0], x.shape[1], -1)
        tiles_out.append(f.cpu().numpy())
        w = torch.stack([to_tensor(tile_image(im, "whole", size), mean, std)[0] for im in imgs]).to(dev)
        whole_out.append(model(w).float().cpu().numpy())
    return np.concatenate(tiles_out), np.concatenate(whole_out)


def aggregate(npz, mode: str) -> np.ndarray:
    tiles, whole = npz["tiles"], npz["whole"]
    if mode == "tile_sum":
        return tiles.sum(1)
    if mode == "tile_mean":
        return tiles.mean(1)
    if mode == "tile_concat":
        return tiles.reshape(len(tiles), -1)
    if mode == "whole":
        return whole
    raise ValueError(f"unknown aggregation {mode}")


def load_embeddings(path: str | Path, image_ids: pd.Series, mode: str) -> np.ndarray:
    npz = np.load(path, allow_pickle=False)
    idx = pd.Series(np.arange(len(npz["image_ids"])), index=npz["image_ids"])
    missing = ~image_ids.isin(idx.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} images not in {path}")
    return aggregate(npz, mode)[idx[image_ids].to_numpy()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--out", default="outputs/embeddings")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-pretrained", action="store_true", help="random weights (tests only)")
    a = ap.parse_args()
    root = Path(a.data)
    imgs = pd.concat([load_train_wide(root / "train.csv")[["image_id", "image_path"]],
                      load_test_images(root / "test.csv")]).reset_index(drop=True)
    tiles, whole = embed_images([root / p for p in imgs["image_path"]], a.backbone, a.img_size,
                                not a.no_pretrained, a.device, a.batch)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.backbone}.npz", image_ids=imgs["image_id"].to_numpy(str),
                        tiles=tiles.astype(np.float32), whole=whole.astype(np.float32),
                        img_size=np.int64(a.img_size or 0), pretrained=np.bool_(not a.no_pretrained))
    print(f"{a.backbone}: tiles {tiles.shape}, whole {whole.shape} -> {out / (a.backbone + '.npz')}")


if __name__ == "__main__":
    main()
