"""Offline inference from an export folder -> submission.csv (works with internet off).

    python -m src.infer --export kaggle_export --data /kaggle/input/csiro-biomass --out submission.csv

Each member predicts component grams for every test image (fine-tuned: mean of fold models with flip
TTA; frozen: embeddings + ridge). Members are combined with the same rule as src/ensemble.py (mean of
log1p components), GDM/Total are derived, and the long-format submission is validated before writing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.backbones import create_backbone, pick_device
from src.check_submission import check
from src.constants import COMPONENTS
from src.data import load_test_images, to_submission
from src.embed import aggregate
from src.ensemble import combine
from src.imaging import load_rgb, tile_image, to_tensor
from src.train import BiomassImages, build_model, predict


def predict_finetuned(member: dict, root: Path, test: pd.DataFrame, data: Path, device) -> np.ndarray:
    cfg = yaml.safe_load((root / member["dir"] / "config.yaml").read_text())
    comps = []
    for ck in member["ckpts"]:
        model = build_model(cfg, [1.0, 1.0, 1.0])
        model.load_state_dict(torch.load(root / member["dir"] / ck, map_location="cpu"), strict=False)
        model.to(device)
        size = model.data_cfg["input_size"][-1]
        mode = "tiles" if cfg["data"]["input_mode"] == "tiles" else "whole"
        ds = BiomassImages(test, data, size, mode, model.data_cfg["mean"], model.data_cfg["std"], cache=False)
        g = predict(model, DataLoader(ds, batch_size=4), device, tta=bool(cfg.get("tta", True)))
        comps.append(np.log1p(g[:, [0, 2, 1]]))  # TARGETS order -> Green, Clover, Dead
    return np.mean(comps, 0)


@torch.no_grad()
def predict_frozen(member: dict, root: Path, test: pd.DataFrame, data: Path, device) -> np.ndarray:
    d = root / member["dir"]
    model, cfg = create_backbone(member["backbone"], pretrained=False, img_size=member.get("img_size"),
                                 weights_path=str(d / "backbone.pt"))
    model.eval().to(device)
    size, mean, std = cfg["input_size"][-1], cfg["mean"], cfg["std"]
    tiles, whole = [], []
    for p in test["image_path"]:
        img = load_rgb(data / p)
        x = to_tensor(tile_image(img, "tiles", size), mean, std).to(device)
        tiles.append(model(x).float().cpu().numpy())
        w = to_tensor(tile_image(img, "whole", size), mean, std).to(device)
        whole.append(model(w).float().cpu().numpy()[0])
    X = aggregate({"tiles": np.stack(tiles), "whole": np.stack(whole)}, member["agg"])
    models = joblib.load(d / "ridge.joblib")
    return np.stack([m.predict(X) for m in models], 1)


def infer(export_dir: Path, data: Path, device: str | None = None) -> pd.DataFrame:
    man = json.loads((export_dir / "manifest.json").read_text())
    test = load_test_images(data / "test.csv")
    dev = pick_device(device)
    logs = []
    for m in man["members"]:
        fn = predict_finetuned if m["kind"] == "finetuned" else predict_frozen
        logs.append(fn(m, export_dir, test, data, dev))
        print(f"member {m['name']}: done", flush=True)
    pred = combine(np.stack(logs))
    pred.insert(0, "image_id", test["image_id"].to_numpy())
    return to_submission(pred, data / "test.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="kaggle_export")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    sub = infer(Path(a.export), Path(a.data), a.device)
    problems = check(sub, pd.read_csv(Path(a.data) / "test.csv"))
    if problems:
        raise SystemExit("submission invalid:\n" + "\n".join(problems))
    sub.to_csv(a.out, index=False)
    print(f"{len(sub)} rows -> {a.out} (validated)")


if __name__ == "__main__":
    main()
