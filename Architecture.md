# CLAUDE.md

Guide for developers and coding agents. The plan is `SPEC.md` (local, gitignored); user docs are `README.md`; each module has its own `README.md`.

## Architecture

```mermaid
flowchart LR
  K[(Kaggle csiro-biomass)] -->|make data| D[data/ train.csv, images]
  D -->|src.splits| S[data/splits S1, S2]
  D --> F[src.features<br/>hand-crafted]
  D --> E[src.embed<br/>frozen backbones .npz]
  F --> B[src.baselines + src.cv<br/>B0, B1, B3]
  E --> B
  D --> T[src.train + src.models<br/>+ src.privileged]
  S --> B
  S --> T
  X[src.experiments<br/>registry E1-E4] --> B
  X --> T
  B --> O[(outputs/EXP/RUN<br/>oof_seed*.csv, fold_scores.csv,<br/>config, commit, env, ckpt)]
  T --> O
  O --> EN[src.ensemble E6]
  EN --> O
  O --> A[src.analysis<br/>tables, errors, saliency, make_all]
  A --> P[paper/tables, paper/figures]
  P --> TEX[paper/main.tex]
  O --> EX[src.export] --> I[src.infer] --> SUB[submission.csv / Kaggle notebook]
```

Shared core used everywhere: `src.constants`, `src.data`, `src.metric`, `src.stats`, `src.run_io`, `src.imaging`, `src.backbones`.

## Commands

```bash
make test                     # always run before committing (synthetic data, ~3 min)
make data splits              # once per machine
python -m src.experiments list
python -m src.experiments run E1 --only frozen   # skips finished runs; --force to redo
python -m src.train --config configs/e1_ft_base.yaml --debug   # 1 fold, 1 seed, 1 epoch
make tables                   # regenerate every table/figure from outputs/
```

## Rules

- Metadata (`State`, `Species`, `Pre_GSHH_NDVI`, `Height_Ave_cm`, `Sampling_Date`) never reaches the inference path. Use it only through `src.privileged` hooks.
- Read folds from `data/splits/*.csv` via `src.splits.load_folds`. Never create splits inside training or baseline code.
- No early stopping or model selection on a validation fold. No tuning on S2 or the Kaggle leaderboard.
- Model in `log1p` space. Constrained runs predict Green, Clover, Dead and derive GDM/Total with `src.data.derive_hierarchy` / `src.models.derive_targets_torch`.
- Augmentations must not remove image area (no random crops).
- Score with `src.metric` only. Training, analysis and tables must share it.
- Every number in `paper/` comes from a file generated into `paper/tables` or `paper/figures`. Use `\todo{}` for missing results. No unverified citations (`verified = {no}` in `refs.bib` until checked).
- Add new runs to the registry in `src/experiments.py`, not as ad-hoc scripts. The run name is the table row label.
- Never commit `data/` (except `data/splits/`), `outputs/`, `kaggle_export/`, weights or credentials.
- Fine-tuning uses 1 seed (configs); frozen runs keep their defaults.

## Code style

- Keep comments minimal: only non-obvious *why*. No section banners, no restating the code.
- One-line module docstrings. Usage and design notes go in the module `README.md`.
- In subclasses, reference the parent method (e.g. "forward() is BiomassNet.forward") instead of re-documenting it.
- Type hints on public functions. Configs are YAML; no hard-coded hyperparameters in code.

## Hardware notes (Apple M5, 16 GB unified memory)

- Training uses MPS. Keep tensors contiguous before backbones (MPS backward fails on non-contiguous views).
- Large backbones at 448 px: embed with batch 2, fine-tune with batch 4. Watch swap (`sysctl vm.swapusage`).
- Run one GPU job at a time; long runs in the background with logs in `outputs/*.log`.

## Git

- One branch per milestone (`milestone/mN-...`). Run `make test`, then merge into `main` with `--no-ff`.
- Author is `iam-nazmul`. No Claude co-author or "Generated with" lines (enforced by `.claude/hooks/guard-git.sh`).

## Where things live

| Need | Go to |
|---|---|
| Module details | `src/README.md`, `src/models/README.md`, `src/analysis/README.md` |
| Configs | `configs/README.md` |
| Tests and fixtures | `tests/README.md` |
| Paper workflow | `paper/README.md` |
| Workflows for agents | `.claude/skills/*`, `.claude/agents/*`, `.claude/references/*` |
