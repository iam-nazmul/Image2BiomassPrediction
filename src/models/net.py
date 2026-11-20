"""Backbone + head models (SPEC.md §5.2).

Heads:
  constrained3      per-tile non-negative grams for Green, Clover, Dead (softplus x scale), summed over
                    tiles (area-additive); GDM and Total derived -> constraints hold by construction
  free5             5 independent log1p outputs from mean-pooled tile features
  free5_consistency free5 + a soft penalty on hierarchy violations (applied in the loss)
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.backbones import create_backbone

HEADS = ("constrained3", "free5", "free5_consistency")


def derive_targets_torch(comp: torch.Tensor) -> torch.Tensor:
    """comp [..., 3] = Green, Clover, Dead grams -> [..., 5] in TARGETS order
    (Green, Dead, Clover, GDM, Total)."""
    green, clover, dead = comp.unbind(-1)
    gdm = green + clover
    return torch.stack([green, dead, clover, gdm, gdm + dead], -1)


def mlp(d_in: int, d_out: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(dropout), nn.Linear(d_in, hidden), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(hidden, d_out))


class BiomassNet(nn.Module):
    def __init__(self, backbone: str, head: str = "constrained3", hidden: int = 512, dropout: float = 0.1,
                 comp_scale: list[float] | None = None, pretrained: bool = True, img_size: int | None = None,
                 freeze: bool = False, weights_path: str | None = None, meta_in: int = 0):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head}")
        self.head_type = head
        self.backbone, self.data_cfg = create_backbone(backbone, pretrained, img_size, weights_path)
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        d = self.backbone.num_features
        self.meta_in = meta_in  # >0 only for a metadata-aware teacher (training only, RQ3)
        out = 3 if head == "constrained3" else 5
        self.head = mlp(d + meta_in, out, hidden, dropout)
        self.register_buffer("comp_scale", torch.tensor(comp_scale or [20.0, 5.0, 10.0], dtype=torch.float32))

    def tile_features(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        if self.freeze:
            self.backbone.eval()
            with torch.no_grad():
                f = self.backbone(x.flatten(0, 1).contiguous())
        else:
            f = self.backbone(x.flatten(0, 1).contiguous())
        return f.float().reshape(b, t, -1)  # reshape: backbone output can be non-contiguous on MPS

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """x [B, T, 3, S, S]; meta [B, meta_in] only for the teacher. Returns grams [B,5], log [B,5], feat [B,D]."""
        f = self.tile_features(x)
        pooled = f.mean(1)
        if self.head_type == "constrained3":
            h_in = f if not self.meta_in else torch.cat([f, meta[:, None].expand(-1, f.shape[1], -1)], -1)
            per_tile = F.softplus(self.head(h_in)) * self.comp_scale  # [B, T, 3] grams per tile
            comp = per_tile.sum(1)
            grams = derive_targets_torch(comp)
            return {"grams": grams, "log": torch.log1p(grams), "comp": comp, "feat": pooled}
        h_in = pooled if not self.meta_in else torch.cat([pooled, meta], -1)
        log = self.head(h_in)
        return {"grams": torch.expm1(log).clamp_min(0), "log": log, "feat": pooled}
