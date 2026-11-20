from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data import load_train_wide
from src.metric import constraint_violation_rate, split_oof
from src.splits import make_s1
from src.train import load_config, run

ROOT = Path(__file__).resolve().parents[1]


def tiny_cfg(synth: Path, out: Path, head: str = "constrained3", mode: str = "none") -> dict:
    wide = load_train_wide(synth / "train.csv")
    split = out / "s1.csv"
    make_s1(wide).to_csv(split, index=False)
    cfg = load_config(str(ROOT / "configs/b2_resnet50_ft.yaml"))
    cfg.update(name=f"test_{head}_{mode}", output_root=str(out), save_ckpt=True)
    cfg["data"].update(root=str(synth), split_file=str(split), folds=[0, 1], tile_size=32)
    cfg["model"].update(backbone="test_tiny", pretrained=False, head=head, head_hidden=16)
    cfg["train"].update(seeds=[0], epochs=1, batch_size=8, device="cpu", verbose=False)
    cfg["metadata"] = {"mode": mode}
    return cfg


@pytest.mark.parametrize("head", ["constrained3", "free5", "free5_consistency"])
def test_train_smoke_writes_valid_outputs(synth, tmp_path, head):
    cfg = tiny_cfg(synth, tmp_path, head)
    fs = run(cfg)
    run_dir = tmp_path / "E1" / cfg["name"]
    oof = pd.read_csv(run_dir / "oof_seed0.csv")
    assert set(fs["fold"]) == {0, 1}
    assert oof.filter(like="_pred").notna().all().all()
    assert (oof.filter(like="_pred") >= 0).all().all()
    if head == "constrained3":
        assert constraint_violation_rate(split_oof(oof)[1], tol_g=1e-3) == 0
    for f in ["config.yaml", "git_commit.txt", "env.txt", "fold_scores.csv", "ckpt/seed0_fold0.pt"]:
        assert (run_dir / f).exists(), f
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["model"]["head"] == head


def test_config_overrides():
    cfg = load_config(str(ROOT / "configs/b2_resnet50_ft.yaml"), ["train.epochs=3", "data.folds=[0, 2]"])
    assert cfg["train"]["epochs"] == 3 and cfg["data"]["folds"] == [0, 2]
