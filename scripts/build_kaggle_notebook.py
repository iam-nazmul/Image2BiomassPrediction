"""Generate notebooks/kaggle_inference.ipynb (offline Kaggle code-competition notebook).

    python scripts/build_kaggle_notebook.py [--code-dataset image2biomass-code] [--export-dataset image2biomass-export]

Attach to the notebook (Kaggle UI, internet OFF):
  - competition data: csiro-biomass
  - a dataset with this repo's src/ folder           (default slug: image2biomass-code)
  - a dataset with the output of `python -m src.export` (default slug: image2biomass-export)
timm/torch/sklearn/lightgbm/joblib come from the Kaggle image; no pip installs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf


def build(code_ds: str, export_ds: str) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell("# Image2Biomass - offline inference\n"
                                 "Runs the exported ensemble on the hidden test set. Internet must be OFF."),
        nbf.v4.new_code_cell(f"""import sys, glob
CODE = glob.glob('/kaggle/input/{code_ds}*')[0]
EXPORT = glob.glob('/kaggle/input/{export_ds}*')[0]
DATA = '/kaggle/input/csiro-biomass'
sys.path.insert(0, CODE)
print(CODE, EXPORT)"""),
        nbf.v4.new_code_cell("""import pandas as pd
from pathlib import Path
from src.infer import infer
from src.check_submission import check
sub = infer(Path(EXPORT), Path(DATA))
problems = check(sub, pd.read_csv(Path(DATA) / 'test.csv'))
assert not problems, problems
sub.to_csv('submission.csv', index=False)
sub.head()"""),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dataset", default="image2biomass-code")
    ap.add_argument("--export-dataset", default="image2biomass-export")
    ap.add_argument("--out", default="notebooks/kaggle_inference.ipynb")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(a.code_dataset, a.export_dataset), a.out)
    print(f"wrote {a.out}")
