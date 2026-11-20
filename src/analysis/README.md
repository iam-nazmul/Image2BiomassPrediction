# src/analysis/

Reads finished runs in `outputs/` and writes to `paper/tables` and `paper/figures`. Never edit the outputs by hand.

| Module | Produces | Entry point |
|---|---|---|
| `tables` | Per-experiment table: mean ± sd, pooled score + bootstrap CI, per-target R², Δ vs `--ref` with Holm p. Run names containing `/` (e.g. `E1/ft_dinov2_b`) refer to other experiments. | `python -m src.analysis.tables E1 --ref ... --out paper/tables/table1_e1` |
| `generalization` | Table 4: S1 vs S2 score, paired-bootstrap gap, per-state S2 score. Pairs come from `src.experiments.E4_PAIRS`. | `make table4` |
| `errors` | Breakdown by State/Species/biomass quintile/clover presence, worst images, seed-ensemble calibration, scatter/residual/calibration PDFs | `make e5` |
| `saliency` | SmoothGrad input×gradient maps from the checkpoint of the fold where the image was held out | `make e5` |
| `make_all` | Calls all of the above for whatever runs exist | `make tables` |

Rules:
- Bold the best result only when it is significantly better than the reference (`tables.to_latex`).
- State and Species are used here for grouping only.
- Figures use the Okabe-Ito palette (`errors.PALETTE`) and must be legible at single-column width.
- Saliency needs `save_ckpt` in the training config. Only the first seed is saved by default.
