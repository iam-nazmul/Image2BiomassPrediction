"""Generate (and optionally execute) notebooks/00_eda.ipynb.

    python scripts/build_eda_notebook.py [--execute]

The notebook writes distribution figures to paper/figures/eda_*.pdf and a summary to
paper/tables/eda_summary.csv. It shows no field photographs (dataset licence: SPEC.md §3.4).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

CELLS = [
    ("md", "# Image2Biomass — exploratory data analysis (M0)\nDistributions only; no photographs are rendered."),
    ("code", """import sys, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.data import load_train_wide
from src.constants import TARGETS
wide = load_train_wide('data/train.csv')
FIG = Path('paper/figures'); FIG.mkdir(parents=True, exist_ok=True)
TAB = Path('paper/tables'); TAB.mkdir(parents=True, exist_ok=True)
print(len(wide), 'training images')"""),
    ("md", "## Sampling design: states, dates, species, groups"),
    ("code", """groups = wide['State'].astype(str) + '_' + wide['Sampling_Date'].astype(str)
summary = {
    'images': len(wide), 'states': wide['State'].nunique(), 'species': wide['Species'].nunique(),
    'sampling_dates': wide['Sampling_Date'].nunique(), 'state_date_groups': groups.nunique(),
    'group_size_min': int(groups.value_counts().min()), 'group_size_median': float(groups.value_counts().median()),
    'group_size_max': int(groups.value_counts().max()),
}
pd.Series(summary).to_frame('value').to_csv(TAB / 'eda_summary.csv')
display(pd.Series(summary))
display(wide['State'].value_counts().rename('images'))
display(wide['Species'].value_counts().rename('images'))"""),
    ("md", "## Targets: distributions, zeros, hierarchy constraints"),
    ("code", """fig, axes = plt.subplots(1, 5, figsize=(14, 2.6))
for ax, t in zip(axes, TARGETS):
    ax.hist(np.log1p(wide[t]), bins=30, color='#0072B2')
    ax.set_title(f"{t}\\nzeros {(wide[t] == 0).mean():.0%}", fontsize=8); ax.set_xlabel('log1p(g)')
fig.tight_layout(); fig.savefig(FIG / 'eda_targets.pdf')
gdm_err = (wide['GDM_g'] - wide['Dry_Green_g'] - wide['Dry_Clover_g']).abs()
tot_err = (wide['Dry_Total_g'] - wide['GDM_g'] - wide['Dry_Dead_g']).abs()
print(f'max |GDM - (Green+Clover)| = {gdm_err.max():.3f} g; max |Total - (GDM+Dead)| = {tot_err.max():.3f} g')
wide[TARGETS].describe().round(2)"""),
    ("md", "## Training-only metadata vs total biomass (privileged information, RQ3)"),
    ("code", """fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, c in zip(axes, ['Pre_GSHH_NDVI', 'Height_Ave_cm']):
    for st, g in wide.groupby('State'):
        ax.scatter(g[c], np.log1p(g['Dry_Total_g']), s=8, alpha=0.7, label=st)
    rho = wide[[c, 'Dry_Total_g']].corr(method='spearman').iloc[0, 1]
    ax.set(xlabel=c, ylabel='log1p(Total g)', title=f'Spearman rho = {rho:.2f}')
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(FIG / 'eda_metadata.pdf')
wide[[*TARGETS, 'Pre_GSHH_NDVI', 'Height_Ave_cm']].corr(method='spearman').round(2)"""),
    ("md", "## Targets by state (motivates the leave-one-state-out split, RQ4)"),
    ("code", """fig, ax = plt.subplots(figsize=(5, 3))
states = sorted(wide['State'].unique())
ax.boxplot([np.log1p(wide.loc[wide['State'] == s, 'Dry_Total_g']) for s in states], tick_labels=states)
ax.set(ylabel='log1p(Total g)', title='Total biomass by state')
fig.tight_layout(); fig.savefig(FIG / 'eda_state.pdf')
wide.groupby('State')[TARGETS].median().round(1)"""),
    ("md", "## Fold balance of the released splits"),
    ("code", """for name in ['s1_groupkfold', 's2_loso']:
    f = pd.read_csv(f'data/splits/{name}.csv').set_index('image_id')['fold']
    d = wide.assign(fold=wide['image_id'].map(f))
    display(d.groupby('fold').agg(images=('image_id', 'size'), mean_total_g=('Dry_Total_g', 'mean'),
                                  states=('State', lambda s: ','.join(sorted(s.unique())))).round(1))"""),
]


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="notebooks/00_eda.ipynb")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    nb = build()
    if a.execute:
        from nbconvert.preprocessors import ExecutePreprocessor
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, a.out)
    print(f"wrote {a.out}" + (" (executed)" if a.execute else ""))
