import re
import subprocess
import sys
from pathlib import Path

from src import experiments
from src.analysis.make_all import make_all

from test_experiments import TINY_TRAIN, patch_registry, synth_with_splits  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def test_paper_citations_resolve_and_no_hand_typed_numbers():
    out = subprocess.run([sys.executable, ".claude/skills/write-paper/scripts/check_paper.py", "paper/"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    assert re.search(r"Cited but not in refs.bib: 0", out)
    assert re.search(r"Hand-typed precise numbers .*: 0", out)


def test_make_all_regenerates_tables_from_outputs(synth_with_splits, tmp_path, monkeypatch):  # noqa: F811
    synth, splits = synth_with_splits
    patch_registry(monkeypatch, splits)
    out = tmp_path / "outputs"
    e1 = {r.name: r for r in experiments.e1_runs()}
    for name in ["b0_mean", "embed_test_tiny", "frozen_test_tiny_ridge", "ft_test_tiny"]:
        experiments.execute(e1[name], str(synth), str(out), [*TINY_TRAIN, "train.seeds=[0, 1]"], False, False)
    paper = tmp_path / "paper"
    done = make_all(out, synth, paper, ref="E1/ft_test_tiny", n_boot=20)
    assert done == ["table1_e1", "e5_main"]
    tex = (paper / "tables" / "table1_e1.tex").read_text()
    assert r"\label{tab:table1_e1}" in tex and "ft\\_test\\_tiny (ref)" in tex
    assert (paper / "figures" / "e5_main_calibration.pdf").exists()


def test_make_all_with_no_runs_is_safe(tmp_path, synth):
    assert make_all(tmp_path / "none", synth, tmp_path / "paper") == []
