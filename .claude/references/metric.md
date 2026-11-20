# Metric

Implementation: `.claude/skills/analyze-results/scripts/metric.py` (copy to `src/metric.py`).

## Definition [CONFIRMED — dataset paper §4.5]
For each target i ∈ {Green, Dead, Clover, GDM, Total}:

```
a_n = log(1 + y_n)            # truth, grams
b_n = log(1 + ŷ_n)            # prediction, grams, clipped at 0
R²_i = 1 − Σ(a_n − b_n)² / Σ(a_n − ā)²
Score = 0.1·R²_Green + 0.1·R²_Dead + 0.1·R²_Clover + 0.2·R²_GDM + 0.5·R²_Total
```

[VERIFY] Whether Kaggle's scorer computes per-target R² and sums (as above) or one R² over all rows pooled with per-row weights. Both give similar rankings but different numbers. Check the Kaggle Evaluation tab; if pooled, add that variant to `metric.py` and report the Kaggle variant as primary.

## Worked example
Three images, Total only (others identical for simplicity):

| y (g) | ŷ (g) | log1p(y) | log1p(ŷ) |
|---|---|---|---|
| 10 | 12 | 2.398 | 2.565 |
| 50 | 40 | 3.932 | 3.714 |
| 100 | 110 | 4.615 | 4.710 |

mean a = 3.648; SS_tot = 1.563 + 0.081 + 0.935 = 2.579; SS_res = 0.028 + 0.048 + 0.009 = 0.085
R² = 1 − 0.085/2.579 ≈ 0.967. Use this as a unit test for `metric.py` (tolerance 1e-3).

## Pitfalls
- R² can be negative; a constant prediction equal to the mean scores 0.
- Log scale means relative errors matter: 2 g wrong on a 5 g clover sample hurts more than 20 g wrong on a 300 g total.
- Many zero targets (clover) → small SS_tot in some folds → unstable per-fold R². Report pooled OOF R² as well as the per-fold mean.
- Predictions must be ≥ 0 before log1p; clip after `expm1`.
- Derived targets (GDM, Total) should be computed from component predictions **in grams**, then logged — not by summing logs.
- Per-fold R² is not the same as pooled-OOF R². State which one each table uses.
