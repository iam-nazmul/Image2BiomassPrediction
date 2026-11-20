"""Feature-matrix baselines: B0 (mean), B1 (hand-crafted + LightGBM), B3 (frozen embeddings + ridge/LightGBM).

    python -m src.baselines --model mean --exp E1 --name b0_mean
    python -m src.baselines --model lgbm --features handcrafted --exp E1 --name b1_handcrafted_lgbm
    python -m src.baselines --model ridge --features emb:dinov2_b:tile_sum --exp E1 --name b3_dinov2_b_ridge

--features: 'none' | 'handcrafted' | 'emb:<backbone>:<agg>' (agg: tile_sum|tile_mean|tile_concat|whole)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv import MODELS, cv_predict
from src.data import load_train_wide
from src.embed import load_embeddings
from src.run_io import make_run_dir, save_provenance, write_results
from src.splits import load_folds
from src.stats import fmt_summary


def build_features(spec: str, wide: pd.DataFrame, feat_dir: Path, emb_dir: Path) -> np.ndarray:
    if spec == "none":
        return np.zeros((len(wide), 1))
    if spec == "handcrafted":
        f = pd.read_csv(feat_dir / "handcrafted.csv").set_index("image_id")
        return f.loc[wide["image_id"]].to_numpy(float)
    if spec.startswith("emb:"):
        _, backbone, agg = spec.split(":")
        return load_embeddings(emb_dir / f"{backbone}.npz", wide["image_id"], agg)
    raise ValueError(f"unknown feature spec {spec}")


def run(args) -> pd.DataFrame:
    root = Path(args.data)
    wide = load_train_wide(root / "train.csv")
    folds = load_folds(args.split, wide)
    X = build_features(args.features, wide, Path(args.feat_dir), Path(args.emb_dir))
    seeds = [0] if args.model in ("mean", "ridge") else args.seeds  # deterministic models: one seed
    oofs = {s: cv_predict(X, wide, folds, MODELS[args.model], args.mode, s) for s in seeds}
    run_dir = make_run_dir(args.exp, args.name, args.out)
    save_provenance(run_dir, {"kind": "baseline", **vars(args), "seeds": seeds})
    fs = write_results(run_dir, oofs)
    print(f"{args.exp}/{args.name}: {fmt_summary(fs)}")
    return fs


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="data/splits/s1_groupkfold.csv")
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--features", default="none")
    ap.add_argument("--mode", choices=["constrained3", "free5"], default="constrained3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--exp", default="E1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--feat-dir", default="outputs/features")
    ap.add_argument("--emb-dir", default="outputs/embeddings")
    ap.add_argument("--out", default="outputs")
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
