# configs/

YAML configs for `src.train`. Experiments reuse these with `--set key=value` overrides from `src/experiments.py`.

| File | Used by |
|---|---|
| `b2_resnet50_ft.yaml` | B2 (supervised CNN fine-tune), tile 384 |
| `e1_ft_base.yaml` | E1 fine-tuned backbones and every E2/E3/E4 fine-tuning run, tile 448 |

Keys:
- `data`: `root`, `split_file`, `folds` (null = all), `input_mode` (`tiles`/`whole`), `tile_size`.
- `model`: `backbone` (key of `src.backbones.BACKBONES` or a timm id), `pretrained`, `freeze`, `head`, `head_hidden`, `dropout`, optional `weights_path`, `grad_checkpointing` (recompute activations to save memory; fine-tuning only).
- `metadata`: `mode` (`none`/`aux_heads`/`distill`), `aux_fields`, `aux_loss_weight`, `distill_weight`, `feat_weight`, `teacher_epochs`.
- `train`: `seeds` (fine-tuning: `[0]`), `epochs`, `batch_size`, `lr` (head), `backbone_lr`, `layer_decay`, `weight_decay`, `warmup_epochs`, `grad_clip`, `device`.
- `augment`: `hflip`, `vflip`, `rot180`, `color_jitter`, `clahe_p`. Area-preserving augmentations only.
- `tta`, `save_ckpt` (`false` / `first_seed` / `all`).

The resolved config of every run is saved to `outputs/<exp>/<name>/config.yaml`. Check it there rather than here when reporting results.
