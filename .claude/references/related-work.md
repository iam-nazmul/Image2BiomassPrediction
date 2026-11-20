# Related work — seed list

Starting points for the `literature-reviewer` agent. **Every entry is [VERIFY] until a primary source is read and BibTeX is confirmed.** Entries were written from memory; titles, years or venues may be slightly wrong. Do not cite from this file directly.

## Dataset and competition
- Dataset paper: *Estimating Pasture Biomass from Top-View Images: A Dataset for Precision Agriculture*, arXiv 2510.22916 (2025). [CONFIRMED exists — authors to copy]
- Top Kaggle solution write-ups for csiro-biomass (discussion forum, GitHub). To find.

## RQ1 — Vision foundation models
- DINOv2: Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv 2304.07193 (2023); TMLR 2024.
- DINOv3: Siméoni et al., arXiv 2508.10104 (2025).
- CLIP: Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- SigLIP: Zhai et al., *Sigmoid Loss for Language Image Pre-Training*, ICCV 2023.
- EVA-02: Fang et al., arXiv 2303.11331 (2023).
- ConvNeXt: Liu et al., *A ConvNet for the 2020s*, CVPR 2022.
- ViT: Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021.
- Search: foundation models / self-supervised features for agriculture and plant phenotyping (2023–2026).

## Pasture / grassland biomass from images
- GrassClover dataset: Skovsen et al., CVPR Workshops 2019 — grass/clover species and biomass fractions from top-view images. Closest prior image dataset.
- Search: "pasture biomass RGB image deep learning", "grass clover ratio estimation", "herbage mass estimation camera", "UAV pasture biomass", "Sentinel-2 pasture biomass", "falling plate meter vs image".
- Search: rising plate meter / NDVI-based biomass estimation (agronomy baselines for context).

## RQ2 — Constrained / hierarchical / additive regression
- Search: "hierarchical regression consistency", "compositional regression deep learning", "counting by density summation" (area-additive features are analogous to density-map counting).
- Lempitsky & Zisserman, *Learning To Count Objects in Images*, NeurIPS 2010 (density summation idea).

## RQ3 — Privileged information and distillation
- Vapnik & Vashist, *A new learning paradigm: Learning using privileged information*, Neural Networks, 2009.
- Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, arXiv 1503.02531 (2015).
- Lopez-Paz, Bottou, Schölkopf & Vapnik, *Unifying distillation and privileged information*, ICLR 2016.
- Search: auxiliary-task learning with metadata in remote sensing / agriculture.

## RQ4 — Domain shift and grouped validation
- Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, Ecography 2017.
- Search: spatial cross-validation in remote sensing / ecology; WILDS benchmark (Koh et al., ICML 2021) for distribution shift.

## RQ5 — Uncertainty and calibration
- Lakshminarayanan, Pritzel & Blundell, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017.
- Kuleshov, Fenner & Ermon, *Accurate Uncertainties for Deep Learning Using Calibrated Regression*, ICML 2018.

## Statistics for model comparison
- Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 2006 (Wilcoxon, multiple comparisons).
- Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal of Statistics, 1979.
