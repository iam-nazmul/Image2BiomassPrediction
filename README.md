# Image2Biomass: pasture biomass from top-view RGB images

Research code for a reproducible study of pasture-biomass estimation on the
[CSIRO Image2Biomass](https://www.kaggle.com/competitions/csiro-biomass) dataset
([dataset paper, arXiv 2510.22916](https://arxiv.org/abs/2510.22916)).

Research questions:
- **RQ1** frozen vs fine-tuned vision foundation models
- **RQ2** a hierarchy-consistent, area-additive head (`GDM = Green + Clover`, `Total = GDM + Dead` by construction)
- **RQ3** training-only field metadata (NDVI, height, species, state) via auxiliary heads or teacher–student distillation
- **RQ4** generalization to unseen states
- **RQ5** failure modes and calibration

## Setup

```bash
make venv                 # Python 3.12 venv with pinned requirements (uses uv)
make test                 # unit + end-to-end tests on synthetic Kaggle-format data
```

Data: accept the competition rules on Kaggle with the account your Kaggle CLI uses, then

```bash
make data                 # download + verify into data/
make splits               # S1 grouped 5-fold and S2 leave-one-state-out -> data/splits/
```

## Experiments

| Make target | Milestone | What it runs | Output |
|---|---|---|---|
| `make baselines` | M2 | B0 mean, B1 hand-crafted + LightGBM, B2 ResNet-50 fine-tune, B3 DINOv2-B embeddings | `outputs/E1/` |
| `make e1` | M3 | 9 frozen backbones + 3 fine-tuned (common 448 px tiles) | Table 1 |
| `make e2 e3` | M4 | head/tiling ablation; auxiliary heads and distillation | Tables 2–3 |
| `make e4 e5` | M5 | leave-one-state-out; error breakdown, calibration, saliency | Table 4, figures |
| `make e6` | M6 | out-of-fold ensemble | Table 6 |
| `make submission` | M6 | offline inference from `kaggle_export/` → validated `submission.csv` | |
| `make tables` | M7 | regenerate every table and figure from `outputs/` | `paper/tables`, `paper/figures` |
| `make reproduce` | M7 | everything above, then the paper PDF (needs LaTeX) | `paper/main.pdf` |

All runs are listed in one registry: `python -m src.experiments list`. Each run writes
`outputs/<exp>/<name>/` with OOF predictions for every seed, fold scores, the resolved config,
the git commit and the package versions.

## Protocol rules (enforced in code and tests)

- Metadata is never a model input at inference; it is used only in training-time heads or teachers.
- Splits come only from `data/splits/*.csv`; nothing is tuned on S2 or the Kaggle leaderboard.
- Fixed epoch counts (no early stopping on the validation fold); 3 seeds × 5 folds.
- Comparisons use paired bootstrap over images with Holm correction; tables are generated, never typed.

## Repository layout

```
src/            data, splits, metric, stats, features, embeddings, models, training, privileged metadata,
                experiments registry, ensemble, export/inference, analysis (tables, errors, saliency)
configs/        training configs (B2 and the E1 fine-tuning base)
tests/          pytest suite on synthetic data (scripts/make_synthetic.py)
paper/          LaTeX draft; tables/ and figures/ are generated
notebooks/      Kaggle offline inference notebook (scripts/build_kaggle_notebook.py)
```

## Data licence

The dataset is provided by CSIRO, Meat & Livestock Australia and Google Australia via Kaggle under the
competition rules. Raw data is not redistributed here. Check the competition's data-use terms before
reusing images or releasing derived artefacts.

## Licence

Code: MIT (see `LICENSE`).
