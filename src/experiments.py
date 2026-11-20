"""Experiment registry and runner (SPEC.md §6). One place that defines every run in the paper.

    python -m src.experiments list
    python -m src.experiments run E1 [--only frozen|ft] [--dry-run] [--set train.epochs=1 ...]

Runs that already have fold_scores.csv are skipped (use --force to redo).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from src import baselines
from src.train import load_config
from src.train import run as train_run

COMMON_TILE = 448  # same tile resolution for every backbone in E1 (avoids resolution confound)

E1_BACKBONES = ["dinov2_s", "dinov2_b", "dinov2_l", "dinov3_b", "clip_b", "siglip_b", "eva02_b",
                "convnext_b", "resnet50"]
E1_FINETUNE = ["dinov2_b", "dinov3_b", "convnext_b"]  # SPEC §10: fine-tune only strong frozen backbones


@dataclass
class Run:
    exp: str
    name: str
    kind: str                       # embed | baseline | train
    args: dict = field(default_factory=dict)
    group: str = ""                 # e.g. frozen / ft, used by --only


def e1_runs() -> list[Run]:
    runs = [Run("E1", "b0_mean", "baseline", {"model": "mean", "features": "none"}, "frozen"),
            Run("E1", "b1_handcrafted_lgbm", "baseline", {"model": "lgbm", "features": "handcrafted"}, "frozen")]
    for b in E1_BACKBONES:
        runs.append(Run("E1", f"embed_{b}", "embed", {"backbone": b, "img_size": COMMON_TILE}, "frozen"))
        runs.append(Run("E1", f"frozen_{b}_ridge", "baseline",
                        {"model": "ridge", "features": f"emb:{b}:tile_sum"}, "frozen"))
    runs.append(Run("E1", "frozen_dinov2_b_lgbm", "baseline",
                    {"model": "lgbm", "features": "emb:dinov2_b:tile_sum"}, "frozen"))
    runs.append(Run("E1", "b2_resnet50_ft", "train", {"config": "configs/b2_resnet50_ft.yaml"}, "ft"))
    for b in E1_FINETUNE:
        runs.append(Run("E1", f"ft_{b}", "train",
                        {"config": "configs/e1_ft_base.yaml", "set": [f"model.backbone={b}"]}, "ft"))
    return runs


ABLATION_BACKBONE = "dinov2_b"  # main model; change only if E1 (S1 CV) shows a clearly better backbone
ABLATION_REF = f"E1/ft_{ABLATION_BACKBONE}"  # constrained3 + tiles, fine-tuned: reused, not retrained


def e2_runs() -> list[Run]:
    """RQ2: head parameterization x input tiling."""
    b = ABLATION_BACKBONE
    runs = []
    for mode in ("constrained3", "free5"):
        for agg in ("tile_sum", "tile_mean", "whole"):
            runs.append(Run("E2", f"frozen_{b}_{mode}_{agg}", "baseline",
                            {"model": "ridge", "features": f"emb:{b}:{agg}", "mode": mode}, "frozen"))
    for head in ("constrained3", "free5", "free5_consistency"):
        for inp in ("tiles", "whole"):
            if (head, inp) == ("constrained3", "tiles"):
                continue  # = ABLATION_REF
            runs.append(Run("E2", f"ft_{b}_{head}_{inp}", "train",
                            {"config": "configs/e1_ft_base.yaml",
                             "set": [f"model.backbone={b}", f"model.head={head}", f"data.input_mode={inp}"]}, "ft"))
    return runs


def e3_runs() -> list[Run]:
    """RQ3: training-only metadata via auxiliary heads or teacher-student distillation."""
    b = ABLATION_BACKBONE
    base = {"config": "configs/e1_ft_base.yaml"}
    runs = [Run("E3", f"ft_{b}_aux_all", "train", {**base, "set": [f"model.backbone={b}", "metadata.mode=aux_heads"]}, "ft"),
            Run("E3", f"ft_{b}_distill_all", "train", {**base, "set": [f"model.backbone={b}", "metadata.mode=distill"]}, "ft")]
    for f in ("Pre_GSHH_NDVI", "Height_Ave_cm", "State", "Species"):
        runs.append(Run("E3", f"ft_{b}_aux_{f}", "train",
                        {**base, "set": [f"model.backbone={b}", "metadata.mode=aux_heads", f"metadata.aux_fields=[{f}]"]}, "ft"))
    return runs


S2 = "{data}/splits/s2_loso.csv"
E4_PAIRS = {  # E4 run -> its S1 counterpart (for the generalization-gap table)
    "s2_b1_handcrafted_lgbm": "E1/b1_handcrafted_lgbm",
    f"s2_frozen_{ABLATION_BACKBONE}_ridge": f"E1/frozen_{ABLATION_BACKBONE}_ridge",
    f"s2_ft_{ABLATION_BACKBONE}": ABLATION_REF,
    f"s2_ft_{ABLATION_BACKBONE}_distill_all": f"E3/ft_{ABLATION_BACKBONE}_distill_all",
}


def e4_runs() -> list[Run]:
    """RQ4: leave-one-state-out (S2) for configs frozen on S1. No tuning on S2 (SPEC.md §4.4)."""
    b = ABLATION_BACKBONE
    base = {"config": "configs/e1_ft_base.yaml", "split": S2}
    return [
        Run("E4", "s2_b1_handcrafted_lgbm", "baseline", {"model": "lgbm", "features": "handcrafted", "split": S2}, "frozen"),
        Run("E4", f"s2_frozen_{b}_ridge", "baseline", {"model": "ridge", "features": f"emb:{b}:tile_sum", "split": S2}, "frozen"),
        Run("E4", f"s2_ft_{b}", "train", {**base, "set": [f"model.backbone={b}"]}, "ft"),
        Run("E4", f"s2_ft_{b}_distill_all", "train", {**base, "set": [f"model.backbone={b}", "metadata.mode=distill"]}, "ft"),
    ]


REGISTRY = {"E1": e1_runs, "E2": e2_runs, "E3": e3_runs, "E4": e4_runs}


def register(exp: str):
    def deco(fn):
        REGISTRY[exp] = fn
        return fn
    return deco


def execute(r: Run, data: str, out: str, extra_set: list[str], force: bool, dry: bool) -> None:
    done = Path(out) / r.exp / r.name / "fold_scores.csv"
    if r.kind == "embed":
        target = Path(out) / "embeddings" / f"{r.args['backbone']}.npz"
        if target.exists() and not force:
            print(f"skip  {r.name} (cached)")
            return
        cmd = ["--data", data, "--backbone", r.args["backbone"], "--out", str(Path(out) / "embeddings")]
        if r.args.get("img_size"):
            cmd += ["--img-size", str(r.args["img_size"])]
        # large backbones: small batches so the 448 px tiles fit in 16 GB unified memory
        cmd += ["--batch", "2" if r.args["backbone"].endswith("_l") else "4"]
        if r.args["backbone"] == "test_tiny":
            cmd += ["--no-pretrained", "--device", "cpu"]
        print(f"embed {r.args['backbone']}")
        if not dry:
            import sys
            from src import embed
            sys.argv = ["embed", *cmd]
            embed.main()
        return
    if done.exists() and not force:
        print(f"skip  {r.exp}/{r.name} (done)")
        return
    print(f"run   {r.exp}/{r.name}")
    if dry:
        return
    if r.kind == "baseline":
        ns = baselines.parser().parse_args(["--name", r.name, "--model", r.args["model"]])
        vars(ns).update(data=data, split=r.args.get("split", "{data}/splits/s1_groupkfold.csv").format(data=data),
                        exp=r.exp, out=out, features=r.args.get("features", "none"),
                        mode=r.args.get("mode", "constrained3"),
                        emb_dir=str(Path(out) / "embeddings"), feat_dir=str(Path(out) / "features"))
        if ns.features == "handcrafted" and not (Path(out) / "features" / "handcrafted.csv").exists():
            from src.features import main as feat_main
            feat_main(data, str(Path(out) / "features" / "handcrafted.csv"))
        baselines.run(ns)
    elif r.kind == "train":
        cfg = load_config(r.args["config"], [*r.args.get("set", []), *extra_set])
        cfg.update(exp_id=r.exp, name=r.name, output_root=out)
        cfg["data"]["root"] = data
        cfg["data"]["split_file"] = r.args.get("split", "{data}/splits/s1_groupkfold.csv").format(data=data)
        from src.privileged import hooks_for
        train_run(cfg, hooks_for(cfg))
    else:
        raise ValueError(r.kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("exp")
    r.add_argument("--only", default=None)
    r.add_argument("--data", default="data")
    r.add_argument("--out", default="outputs")
    r.add_argument("--set", nargs="*", default=[])
    r.add_argument("--force", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "list":
        for exp, fn in REGISTRY.items():
            for run in fn():
                print(f"{exp:3s} {run.group:8s} {run.kind:8s} {run.name}")
        return
    for run in REGISTRY[a.exp]():
        if a.only and run.group != a.only:
            continue
        execute(run, a.data, a.out, a.set, a.force, a.dry_run)


if __name__ == "__main__":
    main()
