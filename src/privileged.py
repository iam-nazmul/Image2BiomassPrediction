"""Training-only metadata / privileged information (RQ3, SPEC.md §5.2).

Modes (config `metadata.mode`):
  none       plain image-only training
  aux_heads  extra heads on the pooled image features predict NDVI, height (regression) and State,
             Species (classification) during training; discarded at inference
  distill    per training fold: (1) train a teacher that sees image + metadata, (2) train the image-only
             student with the usual loss + output matching (log space) + pooled-feature matching to the
             teacher's predictions on the training images

Leakage rules: encoders and the teacher are fit on the training fold only; the student's inference
path takes images only (BiomassNet.forward(x) without meta).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.constants import META_CAT, META_NUM
from src.data import encode_meta, meta_encoders
from src.models import BiomassNet

MODES = ("none", "aux_heads", "distill")


class AuxBiomassNet(BiomassNet):
    """BiomassNet + training-only auxiliary heads on pooled features."""

    def __init__(self, *args, aux_spec: dict[str, int], **kwargs):
        super().__init__(*args, **kwargs)
        d = self.backbone.num_features
        self.aux = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n)) for k, n in aux_spec.items()})

    def extra_parameters(self):
        return list(self.aux.parameters())

    def aux_outputs(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: h(feat) for k, h in self.aux.items()}


def _fields(cfg: dict) -> list[str]:
    fields = cfg["metadata"].get("aux_fields", META_NUM + META_CAT)
    bad = [f for f in fields if f not in META_NUM + META_CAT]
    if bad:
        raise ValueError(f"unknown metadata fields {bad}")
    return fields


def meta_vector(meta: dict[str, np.ndarray], enc: dict, fields: list[str]) -> np.ndarray:
    """Teacher input: standardized numerics (NaN -> 0) + one-hot categoricals (unknown -> zeros)."""
    cols = []
    for f in fields:
        if f in enc["num"]:
            cols.append(np.nan_to_num(meta[f], nan=0.0)[:, None])
        else:
            n = len(enc["cat"][f])
            oh = np.zeros((len(meta[f]), n), np.float32)
            ok = meta[f] >= 0
            oh[np.where(ok)[0], meta[f][ok]] = 1
            cols.append(oh)
    return np.concatenate(cols, 1).astype(np.float32)


def aux_loss(aux_out: dict[str, torch.Tensor], meta: dict[str, torch.Tensor], device) -> torch.Tensor:
    total = torch.zeros((), device=device)
    for k, pred in aux_out.items():
        tgt = meta[k].to(device)
        if pred.shape[-1] == 1:  # numeric
            mask = torch.isfinite(tgt)
            if mask.any():
                total = total + F.mse_loss(pred[:, 0][mask], tgt[mask].float())
        else:
            mask = tgt >= 0
            if mask.any():
                total = total + F.cross_entropy(pred[mask], tgt[mask].long())
    return total


class AuxHooks:
    def __init__(self, cfg: dict):
        self.cfg, self.fields = cfg, _fields(cfg)
        self.w = cfg["metadata"].get("aux_loss_weight", 0.2)

    def meta(self, train_df: pd.DataFrame):
        self.enc = meta_encoders(train_df)
        return {k: v for k, v in encode_meta(train_df, self.enc).items() if k in self.fields}

    def make_model(self, cfg, scale, train_df):
        enc = meta_encoders(train_df)
        spec = {f: (1 if f in enc["num"] else len(enc["cat"][f])) for f in self.fields}
        m = cfg["model"]
        return AuxBiomassNet(m["backbone"], m["head"], m.get("head_hidden", 512), m.get("dropout", 0.1), scale,
                             m.get("pretrained", True), cfg["data"].get("tile_size"), m["freeze"],
                             m.get("weights_path"), aux_spec=spec)

    def extra_loss(self, model, out, batch, device):
        return self.w * aux_loss(model.aux_outputs(out["feat"]), batch["meta"], device)


class DistillHooks:
    """Teacher trained inside make_model() on the training fold, then used as a fixed target."""

    def __init__(self, cfg: dict, root: Path):
        self.cfg, self.fields, self.root = cfg, _fields(cfg), root
        md = cfg["metadata"]
        self.w_out, self.w_feat = md.get("distill_weight", 0.5), md.get("feat_weight", 0.1)

    def meta(self, train_df):
        return None  # the student never sees metadata

    def make_model(self, cfg, scale, train_df):
        from src.train import build_model
        self.teacher_log, self.teacher_feat = self._train_teacher(cfg, scale, train_df)
        return build_model(cfg, scale)

    def extra_loss(self, model, out, batch, device):
        idx = batch["idx"].numpy()
        t_log = torch.from_numpy(self.teacher_log[idx]).to(device)
        loss = self.w_out * F.mse_loss(out["log"], t_log)
        if self.w_feat:
            t_feat = torch.from_numpy(self.teacher_feat[idx]).to(device)
            loss = loss + self.w_feat * F.mse_loss(F.normalize(out["feat"], dim=-1), F.normalize(t_feat, dim=-1))
        return loss

    def _train_teacher(self, cfg, scale, train_df):
        from src.backbones import pick_device
        from src.train import (BiomassImages, biomass_loss, build_model, cosine_with_warmup, make_optimizer,
                               seed_everything)
        dev = pick_device(cfg["train"].get("device"))
        seed_everything(cfg["train"]["seeds"][0])
        enc = meta_encoders(train_df)
        mvec = meta_vector(encode_meta(train_df, enc), enc, self.fields)
        teacher = build_model(cfg, scale, meta_in=mvec.shape[1]).to(dev)
        size = teacher.data_cfg["input_size"][-1]
        mode = "tiles" if cfg["data"]["input_mode"] == "tiles" else "whole"
        mean, std = teacher.data_cfg["mean"], teacher.data_cfg["std"]
        ds = BiomassImages(train_df, self.root, size, mode, mean, std, cfg.get("augment"),
                           {"vec": mvec}, cfg["train"]["seeds"][0])
        t = cfg["train"]
        dl = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, drop_last=len(ds) > t["batch_size"])
        opt = make_optimizer(teacher, cfg)
        epochs = cfg["metadata"].get("teacher_epochs", t["epochs"])
        sched = cosine_with_warmup(opt, max(1, len(dl)), epochs * max(1, len(dl)))
        for _ in range(epochs):
            teacher.train()
            for b in dl:
                out = teacher(b["x"].to(dev), b["meta"]["vec"].to(dev))
                loss = biomass_loss(out, b["y"].to(dev), cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        # teacher targets on the (un-augmented) training images
        teacher.eval()
        ds_eval = BiomassImages(train_df, self.root, size, mode, mean, std, None, {"vec": mvec})
        logs = np.zeros((len(ds_eval), 5), np.float32)
        feats = np.zeros((len(ds_eval), teacher.backbone.num_features), np.float32)
        with torch.no_grad():
            for b in DataLoader(ds_eval, batch_size=t["batch_size"]):
                out = teacher(b["x"].to(dev), b["meta"]["vec"].to(dev))
                logs[b["idx"].numpy()] = out["log"].cpu().numpy()
                feats[b["idx"].numpy()] = out["feat"].cpu().numpy()
        del teacher
        return logs, feats


def hooks_for(cfg: dict):
    mode = cfg.get("metadata", {}).get("mode", "none")
    if mode not in MODES:
        raise ValueError(f"unknown metadata mode {mode}")
    if mode == "none":
        return None
    return AuxHooks(cfg) if mode == "aux_heads" else DistillHooks(cfg, Path(cfg["data"]["root"]))
