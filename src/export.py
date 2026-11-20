"""Export ensemble members into a self-contained folder for offline inference (Kaggle, internet off).

    python -m src.export --members E1/ft_dinov2_b E1/frozen_dinov2_b_ridge --out kaggle_export/

Fine-tuned members: fold checkpoints (first seed) + resolved config; backbone weights are inside the checkpoints.
Frozen-embedding members: backbone state_dict + per-component ridge models refit on ALL training images.
manifest.json lists members and how to run them. Nothing here needs outputs/ at inference time.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

from src.backbones import create_backbone
from src.constants import COMPONENTS
from src.cv import MODELS
from src.data import load_train_wide
from src.embed import load_embeddings


def export(members: list[str], outputs: Path, data: Path, out: Path, emb_dir: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    wide = load_train_wide(data / "train.csv")
    manifest = {"members": []}
    for m in members:
        run_dir = outputs / m
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        dst = out / m.replace("/", "__")
        dst.mkdir(exist_ok=True)
        if cfg.get("kind") == "baseline":
            feat = cfg["features"]
            if not feat.startswith("emb:"):
                raise ValueError(f"{m}: only embedding baselines can be exported (got {feat})")
            _, backbone, agg = feat.split(":")
            npz_path = (emb_dir or outputs / "embeddings") / f"{backbone}.npz"
            npz = np.load(npz_path)
            img_size = int(npz["img_size"]) or None if "img_size" in npz else None
            pretrained = bool(npz["pretrained"]) if "pretrained" in npz else True
            X = load_embeddings(npz_path, wide["image_id"], agg)
            Y = np.log1p(wide[COMPONENTS].to_numpy(float))
            models = [MODELS[cfg["model"]](0).fit(X, Y[:, j]) for j in range(3)]
            joblib.dump(models, dst / "ridge.joblib")
            bb, _ = create_backbone(backbone, pretrained=pretrained, img_size=img_size)  # same weights as embeddings
            torch.save(bb.state_dict(), dst / "backbone.pt")
            manifest["members"].append({"name": m, "kind": "frozen", "dir": dst.name, "backbone": backbone,
                                        "agg": agg, "img_size": img_size, "mode": cfg["mode"]})
        else:
            ckpts = sorted((run_dir / "ckpt").glob("seed*_fold*.pt"))
            seed0 = [c for c in ckpts if c.name.startswith(f"seed{cfg['train']['seeds'][0]}_")]
            if not seed0:
                raise ValueError(f"{m}: no checkpoints (set save_ckpt in the config and rerun)")
            for c in seed0:
                shutil.copy2(c, dst / c.name)
            cfg["model"]["pretrained"] = False
            (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            manifest["members"].append({"name": m, "kind": "finetuned", "dir": dst.name,
                                        "ckpts": [c.name for c in seed0]})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="kaggle_export")
    a = ap.parse_args()
    man = export(a.members, Path(a.outputs), Path(a.data), Path(a.out))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
