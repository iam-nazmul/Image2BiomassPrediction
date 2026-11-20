import json

import nbformat
import pandas as pd
import pytest

from src import experiments
from src.check_submission import check
from src.ensemble import ensemble_oof, member_oofs
from src.export import export
from src.infer import infer
from src.metric import constraint_violation_rate, split_oof

from test_experiments import TINY_TRAIN, patch_registry, synth_with_splits  # noqa: F401


@pytest.fixture()
def two_members(synth_with_splits, tmp_path, monkeypatch):  # noqa: F811
    synth, splits = synth_with_splits
    patch_registry(monkeypatch, splits)
    out = tmp_path / "outputs"
    e1 = {r.name: r for r in experiments.e1_runs()}
    extra = [*TINY_TRAIN, "save_ckpt=first_seed"]
    for name in ["embed_test_tiny", "frozen_test_tiny_ridge", "ft_test_tiny"]:
        experiments.execute(e1[name], str(synth), str(out), extra, False, False)
    return synth, out, ["E1/ft_test_tiny", "E1/frozen_test_tiny_ridge"]


def test_ensemble_oof_is_consistent(two_members):
    _, out, members = two_members
    oofs = member_oofs(out, members)
    for nested in (False, True):
        ens = ensemble_oof(oofs, nested)
        assert len(ens) == len(oofs[0])
        assert constraint_violation_rate(split_oof(ens)[1], tol_g=1e-3) == 0


def test_export_and_offline_infer_make_valid_submission(two_members, tmp_path):
    synth, out, members = two_members
    exp_dir = tmp_path / "export"
    man = export(members, out, synth, exp_dir, emb_dir=out / "embeddings")
    assert [m["kind"] for m in man["members"]] == ["finetuned", "frozen"]
    assert json.loads((exp_dir / "manifest.json").read_text()) == man
    sub = infer(exp_dir, synth, device="cpu")
    assert check(sub, pd.read_csv(synth / "test.csv")) == []


def test_check_submission_catches_problems(synth):
    test = pd.read_csv(synth / "test.csv")
    bad = test[["sample_id"]].assign(target=1.0)
    bad.loc[0, "target"] = -1
    errs = check(bad, test)
    assert any("negative" in e for e in errs) and any("hierarchy" in e for e in errs)
    assert check(bad.iloc[1:], test)  # missing row


def test_kaggle_notebook_builds(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "nb.ipynb"
    subprocess.run([sys.executable, "scripts/build_kaggle_notebook.py", "--out", str(out)], check=True)
    nb = nbformat.read(out, as_version=4)
    src = "\n".join(c.source for c in nb.cells)
    assert "from src.infer import infer" in src and "pip install" not in src
