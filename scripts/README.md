# scripts/

Standalone generators. They are not imported by `src/`, except `make_synthetic.py`, which tests import through `tests/conftest.py`.

| Script | Output |
|---|---|
| `make_synthetic.py OUT [--n N]` | Kaggle-format synthetic dataset (tests and dry runs only; never report its results) |
| `build_eda_notebook.py [--execute]` | `notebooks/00_eda.ipynb`. Commit it without outputs; figures go to `paper/figures/eda_*.pdf` |
| `build_kaggle_notebook.py` | `notebooks/kaggle_inference.ipynb` for the internet-off Kaggle late submission |
- `build_docx.py`: `paper/main.tex` → `paper/main.docx` via pandoc; `pdf2png.swift` renders PDF figures for it.
