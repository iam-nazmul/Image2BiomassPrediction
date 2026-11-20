import numpy as np
import pandas as pd
import pytest
import torch

from src.constants import TARGETS
from src.cv import MODELS, cv_predict
from src.data import load_train_wide
from src.embed import aggregate, embed_images
from src.features import extract
from src.imaging import flip_tta, load_rgb, tile_image
from src.metric import constraint_violation_rate, split_oof, weighted_log_r2
from src.models import BiomassNet, derive_targets_torch
from src.splits import make_s1


@pytest.fixture(scope="module")
def wide_folds(synth):
    wide = load_train_wide(synth / "train.csv")
    return wide, make_s1(wide)["fold"]


def test_tiling_preserves_area_and_count(synth):
    img = load_rgb(synth / "train" / "ID100000.jpg")
    tiles = tile_image(img, "tiles", 64)
    assert len(tiles) == 2 and tiles[0].shape == (64, 64, 3)
    assert len(tile_image(img, "whole", 64)) == 1


def test_tta_views_keep_shape():
    x = torch.randn(2, 2, 3, 8, 8)
    assert all(v.shape == x.shape for v in flip_tta(x))


def test_mean_baseline_scores_about_zero(wide_folds):
    wide, folds = wide_folds
    oof = cv_predict(np.zeros((len(wide), 1)), wide, folds, MODELS["mean"], "free5")
    s, _ = weighted_log_r2(*split_oof(oof))
    assert s < 0.05  # out-of-fold mean prediction cannot beat ~0


def test_handcrafted_lgbm_learns_synthetic_signal(synth, wide_folds):
    wide, folds = wide_folds
    feats = extract(wide[["image_id", "image_path"]], synth)
    X = feats.set_index("image_id").loc[wide["image_id"]].to_numpy(float)
    oof = cv_predict(X, wide, folds, MODELS["ridge"], "constrained3")
    true, pred = split_oof(oof)
    assert weighted_log_r2(true, pred)[0] > 0.2
    assert constraint_violation_rate(pred) == 0


def test_free5_mode_can_violate_but_constrained_cannot(synth, wide_folds):
    wide, folds = wide_folds
    X = np.random.default_rng(0).normal(size=(len(wide), 5))
    _, p5 = split_oof(cv_predict(X, wide, folds, MODELS["ridge"], "free5"))
    _, p3 = split_oof(cv_predict(X, wide, folds, MODELS["ridge"], "constrained3"))
    assert constraint_violation_rate(p3) == 0
    assert constraint_violation_rate(p5) > 0


def test_embeddings_shapes_and_aggregation(synth):
    paths = [synth / "train" / f"ID{100000 + i}.jpg" for i in range(4)]
    tiles, whole = embed_images(paths, "test_tiny", img_size=64, pretrained=False, device="cpu", batch=2)
    assert tiles.shape[:2] == (4, 2) and whole.shape[0] == 4
    npz = {"tiles": tiles, "whole": whole}
    assert np.allclose(aggregate(npz, "tile_sum"), tiles.sum(1))
    assert aggregate(npz, "tile_concat").shape == (4, 2 * tiles.shape[2])


def test_constrained_head_is_consistent_and_additive():
    comp = torch.tensor([[1.0, 2.0, 3.0]])
    full = derive_targets_torch(comp)
    assert full.tolist() == [[1.0, 3.0, 2.0, 3.0, 6.0]]
    net = BiomassNet("test_tiny", "constrained3", hidden=16, pretrained=False)
    out = net(torch.randn(2, 2, 3, 32, 32))
    g = pd.DataFrame(out["grams"].detach().numpy(), columns=TARGETS)
    assert constraint_violation_rate(g, tol_g=1e-4) == 0 and (g >= 0).all().all()
