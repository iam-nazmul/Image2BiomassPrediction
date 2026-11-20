"""Run directories and provenance: outputs/<exp>/<name>/ with config, commit, env, OOF and fold scores."""
from __future__ import annotations

import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.constants import TARGETS
from src.metric import weighted_log_r2

ROOT = Path(__file__).resolve().parents[1]


def make_run_dir(exp: str, name: str, root: str | Path = "outputs") -> Path:
    d = Path(root) / exp / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def save_provenance(run_dir: Path, config: dict) -> None:
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "git_commit.txt").write_text(git_commit() + "\n")
    pkgs = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    (run_dir / "env.txt").write_text("\n".join(pkgs) + "\n")


def oof_frame(image_ids, folds, true: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    d = {"image_id": np.asarray(image_ids), "fold": np.asarray(folds)}
    for t in TARGETS:
        d[f"{t}_true"] = np.asarray(true[t], float)
        d[f"{t}_pred"] = np.clip(np.asarray(pred[t], float), 0, None)
    return pd.DataFrame(d)


def fold_score_rows(oof: pd.DataFrame, seed: int) -> list[dict]:
    rows = []
    for k, g in oof.groupby("fold"):
        true = g[[f"{t}_true" for t in TARGETS]].set_axis(TARGETS, axis=1)
        pred = g[[f"{t}_pred" for t in TARGETS]].set_axis(TARGETS, axis=1)
        s, per = weighted_log_r2(true, pred)
        rows.append({"seed": seed, "fold": int(k), "n": len(g), "score": s, **{f"r2_{t}": v for t, v in per.items()}})
    return rows


def write_results(run_dir: Path, oofs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for seed, oof in oofs.items():
        oof.to_csv(run_dir / f"oof_seed{seed}.csv", index=False)
        rows += fold_score_rows(oof, seed)
    fs = pd.DataFrame(rows)
    fs.to_csv(run_dir / "fold_scores.csv", index=False)
    return fs
