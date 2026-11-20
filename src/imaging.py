"""Image loading, area-preserving tiling and augmentation shared by embedding and training."""
from __future__ import annotations

import random

import cv2
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb(path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"))
    if img.shape[0] > img.shape[1]:  # landscape orientation: long side horizontal
        img = np.rot90(img).copy()
    return img


def n_tiles(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    return max(1, round(w / h))


def tile_image(img: np.ndarray, mode: str, size: int) -> list[np.ndarray]:
    """'whole': squash the full image to size x size.
    'tiles': split along the long side into round(w/h) near-square tiles, each resized to size.
    Every pixel of the quadrat is used exactly once in both modes (no area dropped)."""
    if mode == "whole":
        return [cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)]
    if mode != "tiles":
        raise ValueError(f"unknown tile mode {mode}")
    t = n_tiles(img)
    edges = np.linspace(0, img.shape[1], t + 1).round().astype(int)
    return [cv2.resize(img[:, a:b], (size, size), interpolation=cv2.INTER_AREA) for a, b in zip(edges[:-1], edges[1:])]


def augment(img: np.ndarray, cfg: dict, rng: random.Random) -> np.ndarray:
    """Area-preserving augmentations only (SPEC.md §5.3): flips, 180° rotation, colour jitter, CLAHE."""
    if cfg.get("hflip") and rng.random() < 0.5:
        img = img[:, ::-1]
    if cfg.get("vflip") and rng.random() < 0.5:
        img = img[::-1]
    if cfg.get("rot180") and rng.random() < 0.5:
        img = img[::-1, ::-1]
    img = np.ascontiguousarray(img)
    if rng.random() < cfg.get("clahe_p", 0.0):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    cj = cfg.get("color_jitter", 0.0)
    if cj:
        x = img.astype(np.float32)
        x = x * (1 + rng.uniform(-cj, cj))                                   # brightness
        mean = x.mean()
        x = (x - mean) * (1 + rng.uniform(-cj, cj)) + mean                    # contrast
        gray = x.mean(axis=2, keepdims=True)
        x = (x - gray) * (1 + rng.uniform(-cj, cj)) + gray                    # saturation
        img = np.clip(x, 0, 255).astype(np.uint8)
    return img


def to_tensor(tiles: list[np.ndarray], mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).contiguous().float() / 255.0
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / s  # [T, 3, H, W]


def flip_tta(x: torch.Tensor) -> list[torch.Tensor]:
    """x: [B, T, 3, H, W] tiles in left-to-right order. Flips act on the whole quadrat."""
    return [x, x.flip(-1).flip(1), x.flip(-2)]
