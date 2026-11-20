# tests/

`make test` runs everything on synthetic data on CPU in about 3 minutes. It needs no Kaggle data and no downloads.

- `conftest.py`: session fixture `synth` builds a Kaggle-format dataset with `scripts/make_synthetic.py` (60 train images, 3 test images).
- `test_experiments.py`: `synth_with_splits`, `patch_registry` and `TINY_TRAIN` are shared by the other end-to-end tests. They swap real backbones for `test_tiny` (random-weight ResNet-18) and use 32 px tiles and 1 epoch.
- `test_core.py`: metric (including the hand-computed example in `.claude/references/metric.md`), stats, data, splits.
- `test_baselines.py`, `test_train.py`, `test_privileged.py`, `test_analysis.py`, `test_ensemble_infer.py`, `test_paper.py`: one file per milestone.

Conventions:
- Every new experiment or module gets a `test_tiny` end-to-end test that checks the run-output contract (see `src/README.md`).
- Assert invariants (no constraint violations, no group leakage, image-only inference), not exact scores.
- Tests never download weights: use `pretrained=False` / `--no-pretrained`.
- Known spurious warnings are filtered in `pytest.ini`.
