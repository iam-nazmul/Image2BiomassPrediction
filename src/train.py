"""Fine-tune / train a BiomassNet with fixed folds and seeds (SPEC.md §5, §6).

    python -m src.train --config configs/b2_resnet50_ft.yaml [--set train.epochs=1 data.folds=[0]] [--debug]

Fixed number of epochs; the validation fold is only predicted at the end (no early stopping on it).
Writes outputs/<exp_id>/<name>/{oof_seed*.csv, fold_scores.csv, config.yaml, git_commit.txt, env.txt, ckpt/}.
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.backbones import pick_device
from src.constants import COMPONENTS, TARGETS, WEIGHTS
from src.data import derive_hierarchy, load_train_wide
from src.imaging import augment, flip_tta, load_rgb, tile_image, to_tensor
from src.models import BiomassNet
from src.run_io import make_run_dir, oof_frame, save_provenance, write_results
from src.splits import load_folds
from src.stats import fmt_summary


# ---- config -------------------------------------------------------------
def load_config(path: str, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


# ---- data ---------------------------------------------------------------
class BiomassImages(Dataset):
    def __init__(self, wide: pd.DataFrame, root: Path, size: int, mode: str, mean, std,
                 aug: dict | None = None, meta: dict[str, np.ndarray] | None = None, seed: int = 0,
                 cache: bool = True):
        self.wide, self.root, self.size, self.mode = wide.reset_index(drop=True), root, size, mode
        self.mean, self.std, self.aug, self.meta = mean, std, aug, meta
        self.rng = random.Random(seed)
        self.y = np.log1p(self.wide[TARGETS].to_numpy(np.float32)) if all(t in wide for t in TARGETS) else None
        self._cache: dict[int, np.ndarray] = {} if cache else None

    def __len__(self) -> int:
        return len(self.wide)

    def _img(self, i: int) -> np.ndarray:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        img = load_rgb(self.root / self.wide.loc[i, "image_path"])
        # cache at a working resolution slightly above the tile resolution (memory + decode time)
        h, w = img.shape[:2]
        scale = min(1.0, 1.25 * self.size * max(1, round(w / h)) / w)
        if scale < 1.0:
            import cv2
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if self._cache is not None:
            self._cache[i] = img
        return img

    def __getitem__(self, i: int):
        img = self._img(i)
        if self.aug:
            img = augment(img, self.aug, self.rng)
        x = to_tensor(tile_image(img, self.mode, self.size), self.mean, self.std)
        item = {"x": x, "idx": i}
        if self.y is not None:
            item["y"] = torch.from_numpy(self.y[i])
        if self.meta:
            item["meta"] = {k: torch.as_tensor(v[i]) for k, v in self.meta.items()}
        return item


# ---- loss ---------------------------------------------------------------
def biomass_loss(out: dict, y_log: torch.Tensor, cfg: dict) -> torch.Tensor:
    w = torch.tensor([cfg["loss"]["target_weights"].get(t, WEIGHTS[t]) for t in TARGETS], device=y_log.device)
    loss = (((out["log"] - y_log) ** 2) * w).sum(-1).mean()
    if cfg["model"]["head"] == "free5_consistency":
        g = out["grams"]
        gdm_parts = torch.log1p(g[:, 0] + g[:, 2])
        tot_parts = torch.log1p(g[:, 3] + g[:, 1])
        pen = (out["log"][:, 3] - gdm_parts) ** 2 + (out["log"][:, 4] - tot_parts) ** 2
        loss = loss + cfg["loss"].get("consistency_weight", 0.5) * pen.mean()
    return loss


# ---- optimisation -------------------------------------------------------
def make_optimizer(model: BiomassNet, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    groups = [{"params": [p for p in model.head.parameters()], "lr": t["lr"], "weight_decay": t["weight_decay"]}]
    extra = getattr(model, "extra_parameters", lambda: [])()
    if extra:
        groups.append({"params": extra, "lr": t["lr"], "weight_decay": t["weight_decay"]})
    if not cfg["model"]["freeze"]:
        try:
            from timm.optim import param_groups_layer_decay
            bb = param_groups_layer_decay(model.backbone, weight_decay=t["weight_decay"],
                                          layer_decay=t.get("layer_decay", 0.75))
            for g in bb:
                g["lr"] = t["backbone_lr"] * g.pop("lr_scale", 1.0)
            groups += bb
        except Exception:  # models without a layer group matcher
            groups.append({"params": list(model.backbone.parameters()), "lr": t["backbone_lr"],
                           "weight_decay": t["weight_decay"]})
    return torch.optim.AdamW(groups)


def cosine_with_warmup(opt, warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ---- prediction ---------------------------------------------------------
@torch.no_grad()
def predict(model: BiomassNet, loader: DataLoader, device, tta: bool = True) -> np.ndarray:
    """Grams [N, 5] in TARGETS order. TTA averages component grams (constrained) or log values (free)."""
    model.eval()
    preds = np.zeros((len(loader.dataset), 5), np.float32)
    for batch in loader:
        x = batch["x"].to(device)
        views = flip_tta(x) if tta else [x]
        outs = [model(v) for v in views]
        if model.head_type == "constrained3":
            comp = torch.stack([o["comp"] for o in outs]).mean(0).cpu().numpy()
            g = derive_hierarchy(pd.DataFrame(comp, columns=COMPONENTS)).to_numpy()
        else:
            g = torch.expm1(torch.stack([o["log"] for o in outs]).mean(0)).clamp_min(0).cpu().numpy()
        preds[batch["idx"].numpy()] = g
    return preds


# ---- one fold -----------------------------------------------------------
def build_model(cfg: dict, comp_scale: list[float], meta_in: int = 0) -> BiomassNet:
    m = cfg["model"]
    return BiomassNet(m["backbone"], m["head"], m.get("head_hidden", 512), m.get("dropout", 0.1), comp_scale,
                      m.get("pretrained", True), cfg["data"].get("tile_size"), m["freeze"],
                      m.get("weights_path"), meta_in)


def comp_scale_from(train: pd.DataFrame, n_tiles: int) -> list[float]:
    return [max(float(train[c].mean()) / n_tiles, 1e-3) for c in COMPONENTS]


def train_fold(cfg: dict, wide: pd.DataFrame, tr_idx, va_idx, seed: int, device, root: Path,
               hooks=None) -> tuple[np.ndarray, BiomassNet]:
    """hooks: optional object with make_model(cfg, comp_scale), meta(wide), extra_loss(model, out, batch)."""
    seed_everything(seed)
    t, d = cfg["train"], cfg["data"]
    n_tiles = 2 if d["input_mode"] == "tiles" else 1
    train_df, val_df = wide.iloc[tr_idx], wide.iloc[va_idx]
    scale = comp_scale_from(train_df, n_tiles)
    model = hooks.make_model(cfg, scale, train_df) if hooks else build_model(cfg, scale)
    model.to(device)
    size = model.data_cfg["input_size"][-1]
    mean, std = model.data_cfg["mean"], model.data_cfg["std"]
    mode = "tiles" if d["input_mode"] == "tiles" else "whole"
    meta = hooks.meta(train_df) if hooks else None
    ds_tr = BiomassImages(train_df, root, size, mode, mean, std, cfg.get("augment"), meta, seed)
    ds_va = BiomassImages(val_df, root, size, mode, mean, std)
    nw = t.get("num_workers", 0)
    dl_tr = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True, num_workers=nw, drop_last=len(ds_tr) > t["batch_size"],
                       generator=torch.Generator().manual_seed(seed))
    dl_va = DataLoader(ds_va, batch_size=t["batch_size"], shuffle=False, num_workers=nw)
    opt = make_optimizer(model, cfg)
    total = t["epochs"] * max(1, len(dl_tr))
    sched = cosine_with_warmup(opt, t.get("warmup_epochs", 1) * max(1, len(dl_tr)), total)
    for ep in range(t["epochs"]):
        model.train()
        if model.freeze:
            model.backbone.eval()
        losses = []
        for batch in dl_tr:
            x, y = batch["x"].to(device), batch["y"].to(device)
            out = model(x)
            loss = biomass_loss(out, y, cfg)
            if hooks:
                loss = loss + hooks.extra_loss(model, out, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            opt.step()
            sched.step()
            losses.append(loss.item())
        if t.get("verbose", True):
            print(f"    epoch {ep + 1}/{t['epochs']} loss {np.mean(losses):.4f}", flush=True)
    return predict(model, dl_va, device, tta=bool(cfg.get("tta", True))), model


# ---- full CV run --------------------------------------------------------
def run(cfg: dict, hooks=None) -> pd.DataFrame:
    d = cfg["data"]
    root = Path(d["root"])
    wide = load_train_wide(root / "train.csv")
    if d.get("limit"):
        wide = wide.iloc[: d["limit"]].reset_index(drop=True)
    folds = load_folds(d["split_file"], wide)
    use_folds = d.get("folds") or sorted(folds.unique())
    device = pick_device(cfg["train"].get("device"))
    run_dir = make_run_dir(cfg["exp_id"], cfg["name"], cfg.get("output_root", "outputs"))
    save_provenance(run_dir, cfg)
    oofs = {}
    for seed in cfg["train"]["seeds"]:
        pred = np.full((len(wide), 5), np.nan, np.float32)
        for k in use_folds:
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            t0 = time.time()
            print(f"[{cfg['exp_id']}/{cfg['name']}] seed {seed} fold {k}: train {len(tr_idx)} val {len(va_idx)}", flush=True)
            p, model = train_fold(cfg, wide, tr_idx, va_idx, seed, device, root, hooks)
            pred[va_idx] = p
            if cfg.get("save_ckpt") and (cfg["save_ckpt"] == "all" or seed == cfg["train"]["seeds"][0]):
                (run_dir / "ckpt").mkdir(exist_ok=True)
                torch.save(model.state_dict(), run_dir / "ckpt" / f"seed{seed}_fold{k}.pt")
            print(f"    done in {time.time() - t0:.0f}s", flush=True)
        done = folds.isin(use_folds).to_numpy()
        oofs[seed] = oof_frame(wide["image_id"][done], folds[done], wide[TARGETS][done],
                               pd.DataFrame(pred[done], columns=TARGETS))
    fs = write_results(run_dir, oofs)
    print(f"{cfg['exp_id']}/{cfg['name']}: {fmt_summary(fs)}")
    return fs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.epochs=1")
    ap.add_argument("--debug", action="store_true", help="1 fold, 1 seed, 1 epoch")
    a = ap.parse_args()
    overrides = list(a.set)
    if a.debug:
        overrides += ["train.epochs=1", "train.seeds=[0]", "data.folds=[0]"]
    cfg = load_config(a.config, overrides)
    if a.debug:
        cfg["name"] = cfg["name"] + "_debug"
    from src.privileged import hooks_for  # metadata modes (RQ3); returns None for mode 'none'
    run(cfg, hooks_for(cfg))


if __name__ == "__main__":
    main()
