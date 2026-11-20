import inspect

import numpy as np
import pandas as pd
import pytest
import torch

from src import experiments
from src.analysis.tables import collect
from src.data import encode_meta, load_train_wide, meta_encoders
from src.metric import constraint_violation_rate, split_oof
from src.privileged import AuxBiomassNet, hooks_for, meta_vector
from src.train import predict, run

from test_experiments import TINY_TRAIN, patch_registry, synth_with_splits  # noqa: F401
from test_train import tiny_cfg


@pytest.mark.parametrize("mode", ["aux_heads", "distill"])
def test_privileged_modes_train_and_stay_consistent(synth, tmp_path, mode):
    cfg = tiny_cfg(synth, tmp_path, "constrained3", mode)
    cfg["metadata"].update(aux_fields=["Pre_GSHH_NDVI", "State"], teacher_epochs=1)
    fs = run(cfg, hooks_for(cfg))
    oof = pd.read_csv(tmp_path / "E1" / cfg["name"] / "oof_seed0.csv")
    assert set(fs["fold"]) == {0, 1}
    assert constraint_violation_rate(split_oof(oof)[1], tol_g=1e-3) == 0


def test_inference_path_takes_images_only():
    # predict() calls model(x) with no metadata argument
    assert "meta" not in inspect.getsource(predict)
    net = AuxBiomassNet("test_tiny", "constrained3", hidden=8, pretrained=False, aux_spec={"State": 4})
    out = net(torch.randn(1, 2, 3, 32, 32))
    assert out["grams"].shape == (1, 5)


def test_meta_vector_unknown_category_is_zero(synth):
    wide = load_train_wide(synth / "train.csv")
    enc = meta_encoders(wide.iloc[:10])
    other = wide.iloc[10:].assign(State="Unseen")
    v = meta_vector(encode_meta(other, enc), enc, ["State", "Pre_GSHH_NDVI"])
    n_states = len(enc["cat"]["State"])
    assert np.all(v[:, :n_states] == 0)


def test_unknown_mode_and_field_rejected():
    with pytest.raises(ValueError):
        hooks_for({"metadata": {"mode": "magic"}, "data": {"root": "."}})
    with pytest.raises(ValueError):
        hooks_for({"metadata": {"mode": "aux_heads", "aux_fields": ["Farm"]}, "data": {"root": "."}})


def test_e2_e3_run_and_reference_e1(synth_with_splits, tmp_path, monkeypatch):  # noqa: F811
    synth, splits = synth_with_splits
    patch_registry(monkeypatch, splits)
    monkeypatch.setattr(experiments, "ABLATION_BACKBONE", "test_tiny")
    out = tmp_path / "outputs"
    extra = [*TINY_TRAIN, "metadata.teacher_epochs=1", "data.folds=[0, 1]"]
    ref = next(r for r in experiments.e1_runs() if r.name == "ft_test_tiny")
    experiments.execute(ref, str(synth), str(out), extra, False, False)
    experiments.execute(next(r for r in experiments.e1_runs() if r.name == "embed_test_tiny"),
                        str(synth), str(out), extra, False, False)
    for r in [*experiments.e2_runs()[:2], *experiments.e2_runs()[6:7], *experiments.e3_runs()[:2]]:
        experiments.execute(r, str(synth), str(out), extra, False, False)
    e3 = sorted(p.parent.name for p in (out / "E3").glob("*/fold_scores.csv"))
    assert e3 == ["ft_test_tiny_aux_all", "ft_test_tiny_distill_all"]
    df = collect(out / "E3", ["E1/ft_test_tiny", *e3], "E1/ft_test_tiny", n_boot=20)
    assert set(df["run"]) == {"E1/ft_test_tiny", *e3}
    assert df["diff"].notna().all()
