PY ?= ./venv/bin/python
DATA ?= data

SPLIT ?= $(DATA)/splits/s1_groupkfold.csv
BL = $(PY) -m src.baselines --data $(DATA) --split $(SPLIT)

.PHONY: help venv test data splits features baselines b0 b1 b2 b3 embed-%

help:
	@echo "make venv    - create venv/ and install requirements"
	@echo "make test    - run unit tests (synthetic data)"
	@echo "make data    - download Kaggle data into $(DATA)/ (rules must be accepted)"
	@echo "make splits  - build S1/S2 fold files in $(DATA)/splits/"
	@echo "make baselines - M2: B0 mean, B1 hand-crafted+LGBM, B2 ResNet-50 fine-tune, B3 DINOv2-B embeddings"
	@echo "make embed-<backbone> - cache frozen embeddings, e.g. make embed-dinov2_b"

venv:
	uv venv venv --python 3.12
	VIRTUAL_ENV=venv uv pip install -r requirements.txt

test:
	$(PY) -m pytest tests -q -p no:cacheprovider

data:
	kaggle competitions download -c csiro-biomass -p $(DATA)/
	unzip -q -o $(DATA)/csiro-biomass.zip -d $(DATA)/
	$(PY) .claude/skills/setup-data/scripts/verify_data.py $(DATA)/

splits:
	$(PY) -m src.splits $(DATA)/train.csv $(DATA)/splits/

# ---- M2 baselines (SPEC.md §5.1) ----------------------------------------
features: outputs/features/handcrafted.csv
outputs/features/handcrafted.csv:
	$(PY) -m src.features $(DATA) $@

embed-%:
	$(PY) -m src.embed --data $(DATA) --backbone $*

b0:
	$(BL) --model mean --exp E1 --name b0_mean

b1: features
	$(BL) --model lgbm --features handcrafted --exp E1 --name b1_handcrafted_lgbm

b2:
	$(PY) -m src.train --config configs/b2_resnet50_ft.yaml

b3: embed-dinov2_b
	$(BL) --model ridge --features emb:dinov2_b:tile_sum --exp E1 --name b3_dinov2_b_ridge
	$(BL) --model lgbm --features emb:dinov2_b:tile_sum --exp E1 --name b3_dinov2_b_lgbm

baselines: b0 b1 b3 b2
