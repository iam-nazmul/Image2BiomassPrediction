from pathlib import Path

import pandas as pd
import pytest

from src import experiments
from src.analysis.tables import collect, to_latex
from src.data import load_train_wide
from src.splits import make_s1, make_s2

TINY_TRAIN = ["model.backbone=test_tiny", "model.pretrained=false", "model.head_hidden=16",
              "data.tile_size=32", "train.epochs=1", "train.seeds=[0]", "train.device=cpu",
              "train.verbose=false", "save_ckpt=false"]


@pytest.fixture()
def synth_with_splits(synth, tmp_path):
    data = tmp_path / "data"
    data.symlink_to(synth, target_is_directory=True) if not data.exists() else None
    splits = tmp_path / "splits"
    splits.mkdir()
    wide = load_train_wide(synth / "train.csv")
    make_s1(wide).to_csv(splits / "s1_groupkfold.csv", index=False)
    make_s2(wide).to_csv(splits / "s2_loso.csv", index=False)
    return synth, splits


def patch_registry(monkeypatch, splits: Path):
    monkeypatch.setattr(experiments, "E1_BACKBONES", ["test_tiny"])
    monkeypatch.setattr(experiments, "E1_FINETUNE", ["test_tiny"])
    monkeypatch.setattr(experiments, "COMMON_TILE", 32)
    orig = experiments.execute

    def execute(r, data, out, extra_set, force, dry):
        r.args.setdefault("split", str(splits / "s1_groupkfold.csv"))
        if "features" in r.args and "dinov2_b" in r.args["features"]:
            r.args["features"] = r.args["features"].replace("dinov2_b", "test_tiny")
        return orig(r, data, out, extra_set, force, dry)

    monkeypatch.setattr(experiments, "execute", execute)


def test_e1_end_to_end_and_table(synth_with_splits, tmp_path, monkeypatch):
    synth, splits = synth_with_splits
    patch_registry(monkeypatch, splits)
    out = tmp_path / "outputs"
    for r in experiments.e1_runs():
        experiments.execute(r, str(synth), str(out), TINY_TRAIN, force=False, dry=False)
    runs = sorted(p.parent.name for p in (out / "E1").glob("*/fold_scores.csv"))
    assert {"b0_mean", "b1_handcrafted_lgbm", "frozen_test_tiny_ridge", "b2_resnet50_ft", "ft_test_tiny"} <= set(runs)

    df = collect(out / "E1", None, "b0_mean", n_boot=50)
    assert set(df["run"]) == set(runs)
    assert df.loc[df["run"] == "b0_mean", "diff"].iloc[0] == 0
    tex = to_latex(df, "cap", "tab:t", "b0_mean")
    assert r"\toprule" in tex and "b0\\_mean (ref)" in tex

    # second invocation skips finished runs
    before = (out / "E1" / "b0_mean" / "fold_scores.csv").stat().st_mtime
    experiments.execute(experiments.e1_runs()[0], str(synth), str(out), TINY_TRAIN, False, False)
    assert (out / "E1" / "b0_mean" / "fold_scores.csv").stat().st_mtime == before


def test_registry_lists_all_e1_backbones():
    names = [r.name for r in experiments.e1_runs()]
    for b in experiments.E1_BACKBONES:
        assert f"frozen_{b}_ridge" in names
    assert all(f"ft_{b}" in names for b in experiments.E1_FINETUNE)
