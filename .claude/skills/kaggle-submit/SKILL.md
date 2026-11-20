---
name: kaggle-submit
description: Build and check the offline Kaggle inference notebook, upload model weights as a Kaggle dataset/model, and make a late submission to the csiro-biomass competition. Use when the user asks to submit to Kaggle, get a leaderboard score, or prepare the inference notebook.
---

# Kaggle submission

The Kaggle private LB is an external sanity check only (SPEC.md §4.3). Never pick models or hyperparameters based on it.

## Steps
1. **Pick the model**: use a config already selected on S1 CV. State which one and its OOF score.
2. **Package weights**: put checkpoints + resolved config in a folder and upload as a Kaggle Dataset or Model (private by default):
   ```bash
   kaggle datasets create -p <folder>      # first time
   kaggle datasets version -p <folder> -m "<message>"
   ```
   Uploading publishes to Kaggle: **confirm with the user before each upload**, and keep it private unless they say otherwise.
3. **Notebook**: `notebooks/kaggle_inference.ipynb` must:
   - run with **internet off** (no pip installs from PyPI, no Hugging Face downloads; attach wheels/weights as datasets);
   - read `test.csv`, predict Green/Clover/Dead, derive GDM and Total, `expm1`, clip at 0;
   - write `submission.csv` with columns `sample_id, target`, one row per test `sample_id`;
   - finish well inside the runtime limit (SPEC.md §4, [VERIFY]).
4. **Local check before submitting**: run the inference code on a few train images in test format, then run
   ```bash
   python .claude/skills/kaggle-submit/scripts/check_submission.py submission.csv data/test.csv
   ```
   Do not submit unless it prints `OK`. It confirms:
   - row count equals `test.csv` rows; every `sample_id` present once; no NaN/inf/negative values;
   - constraints hold (GDM = Green + Clover, Total = GDM + Dead).
5. **Submit** (late submission): push the notebook with `kaggle kernels push` and submit its output, or ask the user to click Submit in the Kaggle UI. **Confirm with the user before submitting**, since daily submission counts are limited.
6. **Record** the public/private score in `outputs/kaggle_scores.csv` (`date, config, oof_score, public_lb, private_lb, notebook_version`) and tell the user.

Never print or commit Kaggle credentials.
