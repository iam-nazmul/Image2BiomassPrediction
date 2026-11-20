import numpy as np
import pandas as pd
import pytest

from src.constants import TARGETS
from src.data import derive_hierarchy, load_test_images, load_train_wide, to_submission
from src.metric import constraint_violation_rate, r2, weighted_log_r2
from src.splits import make_s1, make_s2, s1_groups
from src.stats import bootstrap_ci, holm, paired_bootstrap


def frame(vals):
    return pd.DataFrame({t: vals for t in TARGETS})


# ---- metric -------------------------------------------------------------
def test_worked_example_from_references():
    # .claude/references/metric.md: hand-computed R2 ~= 0.967
    assert r2(np.log1p([10, 50, 100]), np.log1p([12, 40, 110])) == pytest.approx(0.967, abs=1e-3)


def test_perfect_and_mean_predictions():
    y = frame([1.0, 5.0, 20.0, 60.0])
    assert weighted_log_r2(y, y)[0] == pytest.approx(1.0)
    mean_pred = frame([np.expm1(np.log1p([1.0, 5.0, 20.0, 60.0]).mean())] * 4)
    assert weighted_log_r2(y, mean_pred)[0] == pytest.approx(0.0, abs=1e-12)


def test_weights_sum_to_one_and_total_dominates():
    y = frame([1.0, 5.0, 20.0, 60.0])
    bad = y.copy()
    bad["Dry_Total_g"] = [60.0, 20.0, 5.0, 1.0]
    s, per = weighted_log_r2(y, bad)
    assert s == pytest.approx(0.5 + 0.5 * per["Dry_Total_g"])


def test_negative_predictions_are_clipped():
    y = frame([1.0, 5.0, 20.0])
    p = frame([-3.0, 5.0, 20.0])
    p0 = frame([0.0, 5.0, 20.0])
    assert weighted_log_r2(y, p)[0] == pytest.approx(weighted_log_r2(y, p0)[0])


def test_derive_hierarchy_has_no_violations():
    comp = pd.DataFrame({"Dry_Green_g": [1, 2], "Dry_Clover_g": [0, 3], "Dry_Dead_g": [4, -1]})
    full = derive_hierarchy(comp)
    assert constraint_violation_rate(full) == 0
    assert (full >= 0).all().all()
    assert full["Dry_Total_g"].tolist() == [5, 5]


# ---- stats --------------------------------------------------------------
def test_holm_matches_definition():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _oof(rng, noise):
    y = rng.gamma(2, 15, (200, 5))
    p = y * rng.lognormal(0, noise, y.shape)
    d = {"image_id": [f"i{k}" for k in range(200)]}
    for j, t in enumerate(TARGETS):
        d[f"{t}_true"], d[f"{t}_pred"] = y[:, j], p[:, j]
    return pd.DataFrame(d)


def test_bootstrap_ci_contains_point():
    oof = _oof(np.random.default_rng(0), 0.3)
    pt, lo, hi = bootstrap_ci(oof, n=200)
    assert lo <= pt <= hi


def test_paired_bootstrap_detects_clear_difference():
    rng = np.random.default_rng(1)
    a = _oof(rng, 0.6)
    b = a.copy()
    for t in TARGETS:
        b[f"{t}_pred"] = b[f"{t}_true"] * np.random.default_rng(2).lognormal(0, 0.1, len(b))
    diff, lo, hi, p = paired_bootstrap(a, b, n=300)
    assert diff > 0 and lo > 0 and p < 0.05


# ---- data + splits ------------------------------------------------------
def test_long_to_wide_and_submission_roundtrip(synth):
    wide = load_train_wide(synth / "train.csv")
    assert len(wide) == 60 and wide["image_id"].is_unique
    assert (wide["GDM_g"] - wide["Dry_Green_g"] - wide["Dry_Clover_g"]).abs().max() < 1e-3
    test = load_test_images(synth / "test.csv")
    pred = test[["image_id"]].assign(**{t: 1.0 for t in TARGETS})
    sub = to_submission(pred, synth / "test.csv")
    assert list(sub.columns) == ["sample_id", "target"]
    assert len(sub) == len(pd.read_csv(synth / "test.csv"))


def test_s1_has_no_group_leakage_and_covers_all(synth):
    wide = load_train_wide(synth / "train.csv")
    s1 = make_s1(wide)
    assert set(s1["fold"]) == set(range(5))
    g = pd.DataFrame({"g": s1_groups(wide), "f": s1["fold"]})
    assert (g.groupby("g")["f"].nunique() == 1).all()


def test_s1_is_deterministic(synth):
    wide = load_train_wide(synth / "train.csv")
    assert make_s1(wide).equals(make_s1(wide))


def test_s2_is_one_state_per_fold(synth):
    wide = load_train_wide(synth / "train.csv")
    s2 = make_s2(wide)
    assert (wide.assign(f=s2["fold"]).groupby("f")["State"].nunique() == 1).all()
