# Image2Biomass: pasture biomass from top-view RGB images

Predict pasture biomass (green, dead and clover dry matter, in grams per 70 × 30 cm quadrat) from a single top-view photo, and reproduce the experiments of our study on the
[CSIRO Image2Biomass](https://www.kaggle.com/competitions/csiro-biomass) dataset
([dataset paper](https://arxiv.org/abs/2510.22916)).

The study asks:
1. How well do modern vision foundation models work, frozen and fine-tuned?
2. Does a model whose outputs always add up (GDM = Green + Clover, Total = GDM + Dead) predict better?
3. Do field measurements taken only during data collection (NDVI, sward height, species) help an image-only model?
4. How well do models transfer to an Australian state they have never seen?
5. Where do they fail, and how reliable are their uncertainty estimates?

## Requirements

- macOS (Apple silicon) or Linux, Python 3.12, [uv](https://docs.astral.sh/uv/)
- A Kaggle account with the [competition rules](https://www.kaggle.com/competitions/csiro-biomass/rules) accepted, and the Kaggle CLI configured for that account
- About 2 GB of disk for the data; a GPU (CUDA or Apple MPS) for fine-tuning

## Quick start

```bash
make venv          # create the Python environment
make test          # check the installation (uses synthetic data, no download)
make data splits   # download the Kaggle data and build the evaluation folds
```

## Reproducing the study

```bash
make baselines     # simple baselines
make e1            # foundation-model benchmark            -> paper/tables/table1_e1
make e2 e3         # consistency and field-metadata studies -> tables 2-3
make e4 e5         # unseen-state test and error analysis  -> table 4, figures
make e6            # ensemble
make tables        # rebuild every table and figure from saved results
make reproduce     # all of the above, then the paper PDF (needs LaTeX)
make kaggle        # fine-tune, ensemble, then a checked submission.csv and Kaggle notebook
make run           # make kaggle, then the remaining experiments, tables and paper
make run-bg        # make run in the background; log in outputs/run.log
```

Runs that have already finished are skipped, so the commands can be stopped and restarted. Results for each run are saved under `outputs/<experiment>/<run>/`.

## Predicting on new images

```bash
make export        # package the trained ensemble into kaggle_export/
make submission    # predict data/test.csv images -> submission.csv (validated)
```

`kaggle_export/` works offline. `notebooks/kaggle_inference.ipynb` runs it on Kaggle with internet disabled.

## Status

The code for all experiments is complete and tested. Experiments are being run on the real data; the paper draft in `paper/` fills in as results arrive.

## Data and licence

The dataset is provided by CSIRO, Meat & Livestock Australia and Google Australia via Kaggle under the competition rules. It is not redistributed here. Only the fold files in `data/splits/` (image IDs) are included.

Code is released under the MIT licence (`LICENSE`).

## Contributing

See `Architecture.md` for architecture, project rules and the development workflow.
