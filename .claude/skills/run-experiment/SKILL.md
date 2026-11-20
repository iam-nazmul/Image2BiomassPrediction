---
name: run-experiment
description: Create a config and run a training experiment (E1–E6 in SPEC.md) with fixed splits, multiple seeds, logging and saved out-of-fold predictions. Use when the user asks to train a model, run a baseline, benchmark a backbone, or run an ablation.
---

# Run an experiment

Experiments must be reproducible and comparable. Read SPEC.md §4–§6 first.

## Rules
- Use only the saved fold files in `data/splits/`. Never create new random splits inside training code.
- Default protocol: **3 seeds × 5 folds** on S1. S2/S3 only for configs already frozen on S1 (no tuning on S2/S3).
- Train on `log1p(target)`. The 3-component constrained head predicts Green, Clover, Dead; GDM and Total are derived by summation.
- No crops that remove image area in augmentation.
- Use metadata only as a training signal (auxiliary heads / teacher). The model's inference path must take the image only.
- Never commit `data/` or `outputs/`.

## Steps
1. **Config**: copy [templates/config_template.yaml](templates/config_template.yaml) to `configs/<exp_id>_<short_name>.yaml`, for example `configs/e1_dinov2b_frozen.yaml`. It must include: `exp_id` (E1–E6), `rq` (RQ1–RQ5), backbone, frozen/fine-tune, input mode (whole / tile-sum), head type, loss weights, metadata mode, split file, seeds, epochs, LR, batch size, augmentations.
2. **Dry run**: run 1 fold, 1 seed, a few steps (`--debug`) to catch errors before the full run.
3. **Full run**:
   ```bash
   python -m src.train --config configs/<file>.yaml
   ```
   For long runs use `run_in_background` and wait for the completion notification instead of polling.
4. **Outputs** go to `outputs/<exp_id>/<config_name>/`:
   - `oof_seed{s}.csv` — `image_id, fold, <5 targets true>, <5 targets pred>` in grams
   - `fold_scores.csv` — per fold × seed: weighted score + per-target R²
   - `config.yaml` (resolved), `git_commit.txt`, `env.txt` (pip freeze), checkpoints
5. **Log** to W&B or MLflow if configured; otherwise the CSVs above are enough.
   `src/train.py` computes scores with `src/metric.py`. If that file is missing, copy it from `.claude/skills/analyze-results/scripts/metric.py` so training and analysis use the same formula.
6. **Report** to the user: mean ± std weighted score, per-target R², comparison to the current best and the relevant baseline, wall-clock time, and any failures. Then suggest running `analyze-results`.

## Compute
Start with frozen-embedding experiments (cache embeddings to `outputs/embeddings/<backbone>.npy`) before fine-tuning. Fine-tune only backbones that are competitive frozen.
