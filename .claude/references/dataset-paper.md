# Dataset paper summary

**Estimating Pasture Biomass from Top-View Images: A Dataset for Precision Agriculture**
arXiv 2510.22916 (v1, 27 Oct 2025) — https://arxiv.org/abs/2510.22916
Authors, BibTeX: [VERIFY] — copy the exact author list from the arXiv page before citing.

Status: summarised from the arXiv HTML version [CONFIRMED]. Section numbers refer to v1.

## What it provides
- The "Image2Biomass Pasture Innovation Challenge" dataset used in the Kaggle competition.
- 1,162 annotated top-view RGB images of pasture quadrats, kept from 3,187 collected (§3–4).
- Exclusions: incomplete cutting, soil contamination, measurement errors or missing data, non-representative species.
- 19 locations across New South Wales, Victoria, Tasmania and Western Australia, 2014–2017.

## Acquisition
- Quadrat 70 cm × 30 cm; images resampled to 2,000 × 1,000 px with aspect ratio preserved.
- Several mostly consumer-grade camera models, natural lighting.
- After photographing, biomass in the quadrat was cut, sorted into components, oven-dried and weighed.

## Annotations (Table 2)
- Targets (grams): Dry_Green_g, Dry_Dead_g, Dry_Clover_g, GDM_g, Dry_Total_g.
- Metadata (train only): Sampling_Date, State, Species, Pre_GSHH_NDVI (GreenSeeker, 0–1), Height_Ave_cm (falling plate meter).
- Metadata is excluded from validation and test sets; models are expected to rely on visual features.

## Evaluation (§4.5)
- Each target log-transformed: log(1 + y).
- R² per target on the transformed values; final score = weighted sum with weights 0.1, 0.1, 0.1, 0.2, 0.5 (Green, Dead, Clover, GDM, Total).
- Total biomass is the primary objective (weight 0.5).

## What to check in the full paper before writing ours
- Any baseline results the authors report (backbones, scores) — we must compare against them. [VERIFY]
- How train/val/test were split (by site? by date? random?) — affects how our S1/S2 splits relate. [VERIFY]
- Licence and data-access statement — feeds SPEC.md §3.4. [VERIFY]
