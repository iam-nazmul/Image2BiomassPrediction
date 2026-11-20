"""E5 error analysis and calibration for one run (RQ5).

    python -m src.analysis.errors outputs/E1/ft_dinov2_b --out paper --tag e5_main

Writes:
  paper/tables/<tag>_breakdown.{csv,tex}  R2 (log) and MAE (g) per target by State, Species,
                                           Total-biomass quintile, and zero/non-zero clover
  paper/tables/<tag>_calibration.csv      ensemble-interval coverage (needs >= 2 seeds)
  paper/tables/<tag>_worst.csv            10 worst images per target (log error)
  paper/figures/<tag>_scatter.pdf         predicted vs true per target (log1p axes)
  paper/figures/<tag>_residuals_state.pdf residuals of Total by State
  paper/figures/<tag>_calibration.pdf     nominal vs empirical coverage
State/Species are used for analysis only, never as model inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from src.constants import TARGETS  # noqa: E402
from src.data import load_train_wide  # noqa: E402
from src.metric import r2  # noqa: E402

SHORT = {"Dry_Green_g": "Green", "Dry_Dead_g": "Dead", "Dry_Clover_g": "Clover", "GDM_g": "GDM", "Dry_Total_g": "Total"}
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]  # colour-blind safe (Okabe-Ito)


def load_seed_oofs(run_dir: Path) -> list[pd.DataFrame]:
    oofs = [pd.read_csv(p).sort_values("image_id").reset_index(drop=True) for p in sorted(run_dir.glob("oof_seed*.csv"))]
    if not oofs:
        raise FileNotFoundError(f"no OOF files in {run_dir}")
    return oofs


def breakdown(oof: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    df = oof.merge(wide[["image_id", "State", "Species"]], on="image_id")
    df["Total_quintile"] = pd.qcut(df["Dry_Total_g_true"].rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
    df["Clover_present"] = np.where(df["Dry_Clover_g_true"] > 0, "clover>0", "clover=0")
    rows = []
    for by in ["State", "Species", "Total_quintile", "Clover_present"]:
        for level, g in df.groupby(by, observed=True):
            row = {"by": by, "level": str(level), "n": len(g)}
            for t in TARGETS:
                yt, yp = g[f"{t}_true"].to_numpy(), g[f"{t}_pred"].to_numpy()
                row[f"R2_{SHORT[t]}"] = r2(np.log1p(yt), np.log1p(yp)) if len(g) > 2 else np.nan
                row[f"MAE_{SHORT[t]}"] = float(np.mean(np.abs(yt - yp)))
            rows.append(row)
    return pd.DataFrame(rows)


def calibration(oofs: list[pd.DataFrame], levels=(0.5, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """Gaussian intervals in log1p space from the seed ensemble (mean, sd across seeds)."""
    if len(oofs) < 2:
        return pd.DataFrame()
    rows = []
    for t in TARGETS:
        preds = np.log1p(np.stack([o[f"{t}_pred"].to_numpy() for o in oofs]))
        mu, sd = preds.mean(0), preds.std(0, ddof=1) + 1e-9
        y = np.log1p(oofs[0][f"{t}_true"].to_numpy())
        for lv in levels:
            z = norm.ppf(0.5 + lv / 2)
            rows.append({"target": SHORT[t], "nominal": lv, "empirical": float(np.mean(np.abs(y - mu) <= z * sd)),
                         "mean_width_log": float(np.mean(2 * z * sd))})
    return pd.DataFrame(rows)


def worst(oof: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        err = np.log1p(oof[f"{t}_pred"]) - np.log1p(oof[f"{t}_true"])
        idx = err.abs().nlargest(k).index
        rows += [{"target": SHORT[t], "image_id": oof.loc[i, "image_id"], "true_g": oof.loc[i, f"{t}_true"],
                  "pred_g": oof.loc[i, f"{t}_pred"], "log_err": float(err[i])} for i in idx]
    return pd.DataFrame(rows)


def plot_scatter(oof: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
    for ax, t, c in zip(axes, TARGETS, PALETTE):
        yt, yp = np.log1p(oof[f"{t}_true"]), np.log1p(oof[f"{t}_pred"])
        lim = (0, max(yt.max(), yp.max()) * 1.05)
        ax.plot(lim, lim, color="#888", lw=0.8, ls="--")
        ax.scatter(yt, yp, s=8, alpha=0.6, color=c, edgecolors="none")
        ax.set(xlim=lim, ylim=lim, title=f"{SHORT[t]}  R²={r2(yt, yp):.2f}", xlabel="log1p(true g)")
    axes[0].set_ylabel("log1p(pred g)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_residuals_by_state(oof: pd.DataFrame, wide: pd.DataFrame, path: Path) -> None:
    df = oof.merge(wide[["image_id", "State"]], on="image_id")
    df["res"] = np.log1p(df["Dry_Total_g_pred"]) - np.log1p(df["Dry_Total_g_true"])
    states = sorted(df["State"].unique())
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.boxplot([df.loc[df["State"] == s, "res"] for s in states], tick_labels=states, showfliers=True)
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set(ylabel="log residual (Total)", title="Total biomass residuals by state")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(cal: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color="#888", lw=0.8, ls="--")
    for (t, g), c in zip(cal.groupby("target", sort=False), PALETTE):
        ax.plot(g["nominal"], g["empirical"], marker="o", ms=3, color=c, label=t)
    ax.set(xlabel="nominal coverage", ylabel="empirical coverage", title="Seed-ensemble intervals", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def breakdown_latex(df: pd.DataFrame, tag: str) -> str:
    cols = [f"R2_{s}" for s in SHORT.values()]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Error breakdown (pooled OOF, log-space R$^2$ per target).}", rf"\label{{tab:{tag}_breakdown}}",
             r"\begin{tabular}{llr" + "c" * len(cols) + "}", r"\toprule",
             "Group & Level & $n$ & " + " & ".join(SHORT.values()) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join([r["by"].replace("_", " "), str(r["level"]).replace("_", r"\_"), str(r["n"]),
                                 *["--" if pd.isna(r[c]) else f"{r[c]:.2f}" for c in cols]]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def analyze(run_dir: Path, data: Path, out: Path, tag: str) -> dict[str, Path]:
    wide = load_train_wide(data / "train.csv")
    oofs = load_seed_oofs(run_dir)
    oof = pd.concat(oofs).groupby("image_id", as_index=False).mean(numeric_only=True)
    tdir, fdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    files = {}
    bd = breakdown(oof, wide)
    bd.to_csv(tdir / f"{tag}_breakdown.csv", index=False)
    (tdir / f"{tag}_breakdown.tex").write_text(breakdown_latex(bd, tag))
    files["breakdown"] = tdir / f"{tag}_breakdown.csv"
    worst(oof).to_csv(tdir / f"{tag}_worst.csv", index=False)
    plot_scatter(oof, fdir / f"{tag}_scatter.pdf")
    plot_residuals_by_state(oof, wide, fdir / f"{tag}_residuals_state.pdf")
    files["scatter"] = fdir / f"{tag}_scatter.pdf"
    cal = calibration(oofs)
    if not cal.empty:
        cal.to_csv(tdir / f"{tag}_calibration.csv", index=False)
        plot_calibration(cal, fdir / f"{tag}_calibration.pdf")
        files["calibration"] = tdir / f"{tag}_calibration.csv"
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--tag", default="e5_main")
    a = ap.parse_args()
    for k, v in analyze(Path(a.run_dir), Path(a.data), Path(a.out), a.tag).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
