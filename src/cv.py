"""Cross-validation for feature-matrix models (B0, B1, B3).

Targets are modelled in log1p space. Modes:
  constrained3 - fit Green, Clover, Dead; derive GDM and Total in grams (constraints exact)
  free5        - fit all 5 targets independently
Fixed hyperparameter grids only; no selection on the validation fold.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.constants import COMPONENTS, TARGETS
from src.data import derive_hierarchy
from src.run_io import oof_frame

ModelFactory = Callable[[int], object]  # seed -> unfitted single-output regressor


def cv_predict(X: np.ndarray, wide: pd.DataFrame, folds: pd.Series, make_model: ModelFactory,
               mode: str = "constrained3", seed: int = 0) -> pd.DataFrame:
    if mode not in ("constrained3", "free5"):
        raise ValueError(f"unknown mode {mode}")
    cols = COMPONENTS if mode == "constrained3" else TARGETS
    Y = np.log1p(wide[cols].to_numpy(float))
    pred_log = np.full((len(wide), len(cols)), np.nan)
    for k in sorted(folds.unique()):
        tr, va = (folds != k).to_numpy(), (folds == k).to_numpy()
        for j in range(len(cols)):
            m = make_model(seed)
            m.fit(X[tr], Y[tr, j])
            pred_log[va, j] = m.predict(X[va])
    pred = pd.DataFrame(np.clip(np.expm1(pred_log), 0, None), columns=cols)
    pred = derive_hierarchy(pred) if mode == "constrained3" else pred[TARGETS]
    return oof_frame(wide["image_id"], folds, wide[TARGETS], pred)


# ---- model factories ----------------------------------------------------
def mean_model(seed: int):
    from sklearn.dummy import DummyRegressor
    return DummyRegressor(strategy="mean")


def ridge_model(seed: int):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    # RidgeCV chooses alpha by efficient LOO on the training fold only.
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))


def lgbm_model(seed: int):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                         random_state=seed, verbose=-1)


MODELS = {"mean": mean_model, "ridge": ridge_model, "lgbm": lgbm_model}
