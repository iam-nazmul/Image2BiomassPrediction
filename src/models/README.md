# src/models/

`BiomassNet(backbone, head, ...)`: timm backbone → per-tile features `[B, T, D]` → head.

| Head | Output | Constraints |
|---|---|---|
| `constrained3` | softplus(MLP(tile)) × `comp_scale` per tile, summed over tiles → Green, Clover, Dead → `derive_targets_torch` | exact by construction, area-additive |
| `free5` | MLP(mean-pooled features) → 5 log1p values | none |
| `free5_consistency` | as `free5`; `src.train.biomass_loss` adds a hierarchy penalty | soft |

`forward(x, meta=None)` returns `grams [B,5]`, `log [B,5]`, `feat [B,D]`, plus `comp [B,3]` for `constrained3`.

- `meta` is only passed by the distillation teacher (`meta_in > 0`). Inference calls `forward(x)`.
- `comp_scale` is a buffer saved in checkpoints. It is set from the training-fold component means divided by the tile count.
- Target order is always `src.constants.TARGETS` (Green, Dead, Clover, GDM, Total). Component order is `COMPONENTS` (Green, Clover, Dead).
- Subclasses (e.g. `src.privileged.AuxBiomassNet`) must keep `forward` image-only and expose extra trainable params through `extra_parameters()`.
