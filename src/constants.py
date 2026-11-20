"""Targets, metric weights and metadata column names."""

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
WEIGHTS = {"Dry_Green_g": 0.1, "Dry_Dead_g": 0.1, "Dry_Clover_g": 0.1, "GDM_g": 0.2, "Dry_Total_g": 0.5}

# Independent components; GDM and Total are derived from these (constrained parameterization).
COMPONENTS = ["Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g"]

# Train-only metadata. Never a model input at inference time.
META_NUM = ["Pre_GSHH_NDVI", "Height_Ave_cm"]
META_CAT = ["State", "Species"]
META_COLS = ["Sampling_Date", *META_CAT, *META_NUM]

QUADRAT_M2 = 0.7 * 0.3
G_TO_KG_HA = 1000 / 21  # grams per 0.21 m^2 quadrat -> kg DM/ha
