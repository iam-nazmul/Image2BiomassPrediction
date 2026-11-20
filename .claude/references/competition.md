# CSIRO – Image2Biomass Prediction (Kaggle)

- Kaggle: https://www.kaggle.com/competitions/csiro-biomass (slug `csiro-biomass`)
- The Kaggle pages are JavaScript-rendered and could not be fetched automatically. Rules, Data and Evaluation tab details need a logged-in browser or the Kaggle CLI.

## Organisation [CONFIRMED — CSIRO news, 2025-10-29]
- Hosts: CSIRO with Meat & Livestock Australia (MLA) and Google Australia.
- Prize pool: US$75,000. Split between places: [VERIFY].
- Launched 2025-10-29, closed 2026-01-28.
- Source: https://www.csiro.au/en/news/All/News/2025/October/Kaggle-competition

## Result [CONFIRMED — CSIRO news, April 2026]
- 1st place: team "卷不动了" (China). Score: [VERIFY].
- Source: https://www.csiro.au/en/news/All/News/2026/April/New-AI-tools-find-smarter-ways-to-measure-pasture
- One participant write-up: public LB 0.7169, private LB 0.6172, rank 167 / 3,802 teams; Dry_Dead_g OOF R² 0.698 (self-reported, unofficial). Source: https://zenodo.org/records/18864491

## Data (from the dataset paper) [CONFIRMED — arXiv 2510.22916]
- 1,162 annotated images (from 3,187 collected), 19 sites, 4 states (NSW, VIC, TAS, WA), 2014–2017.
- Quadrat 70 cm × 30 cm; images resampled to about 2000 × 1000 px.
- Train-only metadata: Sampling_Date, State, Species, Pre_GSHH_NDVI, Height_Ave_cm.
- Test/validation have no metadata.

## Kaggle file format [VERIFY — from memory]
- `train.csv` long format: `sample_id, image_path, Sampling_Date, State, Species, Pre_GSHH_NDVI, Height_Ave_cm, target_name, target`.
- `sample_id = <image_id>__<target_name>`.
- `test.csv`: `sample_id, image_path, target_name`. Submission: `sample_id, target`.
- Code competition, internet off, about 9 h runtime limit.
- Check with `.claude/skills/setup-data/scripts/verify_data.py`.

## Targets (grams per quadrat) [CONFIRMED — arXiv 2510.22916]
| Target | Meaning | Weight |
|---|---|---|
| Dry_Green_g | Green vegetation excluding clover | 0.1 |
| Dry_Dead_g | Senescent (dead) material | 0.1 |
| Dry_Clover_g | Clover | 0.1 |
| GDM_g | Green dry matter = Green + Clover | 0.2 |
| Dry_Total_g | Total dry biomass | 0.5 |

## Glossary
| Term | Meaning |
|---|---|
| Quadrat | Fixed-size frame placed on the ground; everything inside is cut, dried and weighed |
| DM | Dry matter: plant mass after oven drying |
| GDM | Green dry matter: living green material (grass + clover) |
| Senescent | Dead or dying plant material |
| Clover | Legume (*Trifolium* spp.) often sown with grass to fix nitrogen |
| NDVI | Normalised Difference Vegetation Index, (NIR − Red)/(NIR + Red); here from a GreenSeeker handheld sensor |
| Falling plate meter | Plate dropped on the pasture to measure compressed height |
| kg DM/ha | Standard pasture unit. 1 g per 0.21 m² quadrat = 1000/21 ≈ 47.6 kg DM/ha |
| LUPI | Learning Using Privileged Information: extra features available only at training time |
| OOF | Out-of-fold predictions from cross-validation |
