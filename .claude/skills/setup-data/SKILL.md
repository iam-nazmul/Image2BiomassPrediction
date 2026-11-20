---
name: setup-data
description: Download the CSIRO Image2Biomass Kaggle data, check it against SPEC.md, build the S1/S2/S3 fold splits and resolve [VERIFY] items. Use when setting up the project on a new machine, when data/ is missing, or when the user asks to verify the data format, licence or splits.
---

# Set up data and splits

Follow SPEC.md §3 and §4.3. SPEC.md is the source of truth; update it when facts change.

## 1. Download
1. Check that the Kaggle CLI is installed and authenticated (`kaggle --version`, `~/.kaggle/kaggle.json` exists). If not, tell the user how to set it up. Never ask for or print the API key.
2. Download into `data/` (gitignored):
   ```bash
   kaggle competitions download -c csiro-biomass -p data/
   unzip -q -o data/csiro-biomass.zip -d data/
   ```
   If the download is refused (rules not accepted), ask the user to accept the competition rules on Kaggle.
3. Make sure `data/` is in `.gitignore`. Raw data is never committed.

## 2. Verify against SPEC.md
Run the bundled checker first:
```bash
python .claude/skills/setup-data/scripts/verify_data.py data/
```
It covers the items below. Then check and report:
- Files present vs. SPEC.md §3.2 layout.
- `train.csv` / `test.csv` / `sample_submission.csv` columns and the `sample_id` pattern.
- Row counts: images × 5 targets.
- Target names match SPEC.md §3.3 exactly.
- Hierarchy constraints hold on train: `GDM_g ≈ Dry_Green_g + Dry_Clover_g` and `Dry_Total_g ≈ GDM_g + Dry_Dead_g`. Report the max absolute error and how many rows break them.
- Image sizes (sample of images) and whether any image is missing.
- Zero-rate per target.

For every [VERIFY] item that is now confirmed or disproved, edit SPEC.md: fix the fact and remove the [VERIFY] tag. Leave [VERIFY] on anything still unchecked.

## 3. Licence check (SPEC.md §3.4, publication blocker)
Read the Kaggle Rules tab text (ask the user to paste it if it can't be fetched) and the dataset licence. Summarise what it allows for: publishing results, showing sample images, releasing fold splits and trained weights. Record the conclusion in SPEC.md §3.4. Do not decide this on the user's behalf if the text is ambiguous; flag it.

## 4. Build splits
Copy [scripts/make_splits.py](scripts/make_splits.py) to `src/splits.py` if missing (adjust if the real columns differ), then run:
```bash
python src/splits.py data/train.csv data/splits/
```
It writes these files to `data/splits/`:
- `s1_groupkfold.csv`: 5-fold GroupKFold, groups = `State + Sampling_Date`, stratified on binned `Dry_Total_g` (use StratifiedGroupKFold, seed 42).
- `s2_loso.csv`: leave-one-state-out.
- `s3_site.csv`: only if a site identifier can be recovered; otherwise note in SPEC.md that S3 is not possible.

Each file: `image_id, fold`. Check that no group appears in two folds and print per-fold image counts and target means.

Also run a near-duplicate check (embedding cosine similarity > 0.98 across folds) and report any cross-fold pairs.
