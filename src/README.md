# src/

Research code. Entry points are `python -m src.<module>`.

| Module | Role | Entry point |
|---|---|---|
| `constants` | Targets, metric weights, metadata columns, unit conversion | – |
| `data` | `load_train_wide` (long → one row per image), `load_test_images`, `derive_hierarchy`, `to_submission`, metadata encoders | – |
| `metric` | Weighted log1p R² (`weighted_log_r2`), secondary metrics, constraint-violation rate | `python -m src.metric OOF_CSV` |
| `stats` | `summary`, `bootstrap_ci`, `paired_bootstrap`, `paired_wilcoxon`, `holm`, `compare(run_dirs)` | `python -m src.stats compare A B ...` |
| `splits` | `make_s1` (StratifiedGroupKFold, groups = State+Sampling_Date), `make_s2` (LOSO), `load_folds` | `make splits` |
| `run_io` | `outputs/<exp>/<name>/` layout, provenance, OOF frames, fold scores | – |
| `features` | Hand-crafted colour/texture features (B1) | `make features` |
| `imaging` | `load_rgb`, `tile_image`, `augment`, `to_tensor`, `flip_tta` | – |
| `backbones` | `BACKBONES` name → timm id, `create_backbone`, `pick_device` | – |
| `embed` | Frozen embeddings → `.npz` (`tiles [N,T,D]`, `whole [N,D]`, `img_size`, `pretrained`) | `make embed-dinov2_b` |
| `cv` | `cv_predict(X, wide, folds, model_factory, mode)`; `MODELS` = mean, ridge, lgbm | – |
| `baselines` | CLI for B0/B1/B3 on top of `cv` | `python -m src.baselines --help` |
| `train` | `run(cfg, hooks)` fine-tuning: fixed epochs, flip TTA, OOF + checkpoints | `python -m src.train --config ...` |
| `privileged` | `hooks_for(cfg)` → `AuxHooks` / `DistillHooks` (RQ3) | via `metadata.mode` in config |
| `experiments` | Registry `REGISTRY[E1..E4]` of `Run`s; `execute` skips finished runs | `python -m src.experiments run E1` |
| `ensemble` | OOF ensemble: mean of log1p components, optional fold-nested NNLS | `make e6` |
| `export` / `infer` | Self-contained export folder; offline inference → validated submission | `make submission` |
| `check_submission` | Submission validator | `python -m src.check_submission SUB TEST` |
| `models/` | `BiomassNet` and heads | see `models/README.md` |
| `analysis/` | Tables, generalization gap, errors, saliency, `make_all` | see `analysis/README.md` |

## Run outputs contract

Every run directory contains `config.yaml`, `git_commit.txt`, `env.txt`, `fold_scores.csv` (`seed, fold, n, score, r2_<target>`) and `oof_seed<s>.csv` (`image_id, fold, <target>_true, <target>_pred` in grams). Fine-tuned runs may add `ckpt/seed<s>_fold<k>.pt`. Analysis code relies only on this contract.

## Training hooks

`src.train.train_fold` accepts an optional hooks object with:
- `make_model(cfg, comp_scale, train_df)`
- `meta(train_df)`
- `extra_loss(model, out, batch, device)`

`src.privileged` implements it. New training-only signals should be added as hooks, never as model inputs.

## Adding an experiment

1. Add `Run(...)` entries to a registry function in `experiments.py` and register it in `REGISTRY`.
2. Use `{data}` in split paths. Use `set=[...]` overrides on an existing config rather than new config files when possible.
3. Add a table step in `analysis/make_all.py`.
4. Cover it with a tiny `test_tiny` run in `tests/`.
