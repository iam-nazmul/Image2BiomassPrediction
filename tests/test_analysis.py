import pandas as pd

from src import experiments
from src.analysis.errors import analyze, calibration, load_seed_oofs
from src.analysis.generalization import gap_table, to_latex
from src.analysis.saliency import figure
from src.data import load_train_wide
from src.splits import make_s1, make_s2
from src.train import run

from test_experiments import TINY_TRAIN, patch_registry, synth_with_splits  # noqa: F401
from test_train import tiny_cfg


def test_e4_gap_table(synth_with_splits, tmp_path, monkeypatch):  # noqa: F811
    synth, splits = synth_with_splits
    wide = load_train_wide(synth / "train.csv")
    (synth / "splits").mkdir(exist_ok=True)
    make_s1(wide).to_csv(synth / "splits" / "s1_groupkfold.csv", index=False)
    make_s2(wide).to_csv(synth / "splits" / "s2_loso.csv", index=False)
    patch_registry(monkeypatch, splits)
    monkeypatch.setattr(experiments, "ABLATION_BACKBONE", "test_tiny")
    out = tmp_path / "outputs"
    e1 = {r.name: r for r in experiments.e1_runs()}
    for name in ["embed_test_tiny", "frozen_test_tiny_ridge", "b1_handcrafted_lgbm"]:
        experiments.execute(e1[name], str(synth), str(out), TINY_TRAIN, False, False)
    for r in experiments.e4_runs()[:2]:
        r.args["split"] = "{data}/splits/s2_loso.csv"
        experiments.execute(r, str(synth), str(out), TINY_TRAIN, False, False)
    fs = pd.read_csv(out / "E4" / "s2_frozen_test_tiny_ridge" / "fold_scores.csv")
    assert sorted(fs["fold"]) == [0, 1, 2, 3]  # one fold per state
    pairs = {"s2_frozen_test_tiny_ridge": "E1/frozen_test_tiny_ridge", "s2_b1_handcrafted_lgbm": "E1/b1_handcrafted_lgbm"}
    df = gap_table(out, pairs, wide, n_boot=50)
    assert len(df) == 2 and {"S1", "S2", "gap", "S2_NSW", "S2_WA"} <= set(df.columns)
    assert r"\toprule" in to_latex(df)


def test_errors_calibration_and_saliency(synth, tmp_path):
    cfg = tiny_cfg(synth, tmp_path, "constrained3")
    cfg["train"]["seeds"] = [0, 1]
    run(cfg)
    run_dir = tmp_path / "E1" / cfg["name"]
    files = analyze(run_dir, synth, tmp_path / "paper", "t")
    assert {"breakdown", "scatter", "calibration"} <= set(files)
    bd = pd.read_csv(files["breakdown"])
    assert set(bd["by"]) == {"State", "Species", "Total_quintile", "Clover_present"}
    cal = calibration(load_seed_oofs(run_dir))
    assert cal["empirical"].between(0, 1).all()
    oof = pd.read_csv(run_dir / "oof_seed0.csv")
    out = figure(run_dir, oof["image_id"].iloc[:2].tolist(), "Dry_Dead_g", synth, tmp_path / "sal.pdf")
    assert out.exists() and out.stat().st_size > 1000
