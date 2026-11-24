PY ?= ./venv/bin/python
DATA ?= data

SPLIT ?= $(DATA)/splits/s1_groupkfold.csv
BL = $(PY) -m src.baselines --data $(DATA) --split $(SPLIT)

.PHONY: help venv test data splits features baselines b0 b1 b2 b3 embed-% e1 e1-frozen e1-ft table1 e2 e3 table2 table3 e4 e5 table4 e6 export kaggle-notebook submission tables paper docx check-paper reproduce run run-bg kaggle

help:
	@echo "make venv    - create venv/ and install requirements"
	@echo "make test    - run unit tests (synthetic data)"
	@echo "make data    - download Kaggle data into $(DATA)/ (rules must be accepted)"
	@echo "make splits  - build S1/S2 fold files in $(DATA)/splits/"
	@echo "make baselines - M2: B0 mean, B1 hand-crafted+LGBM, B2 ResNet-50 fine-tune, B3 DINOv2-B embeddings"
	@echo "make embed-<backbone> - cache frozen embeddings, e.g. make embed-dinov2_b"
	@echo "make e1       - M3: E1 foundation-model benchmark (e1-frozen, e1-ft) + Table 1"
	@echo "make e2 e3    - M4: E2 head/tiling ablation (RQ2), E3 privileged metadata (RQ3) + Tables 2-3"
	@echo "make e4 e5    - M5: E4 leave-one-state-out (RQ4) + Table 4; E5 errors, calibration, saliency (RQ5)"
	@echo "make e6       - M6: ensemble OOF; make export submission kaggle-notebook for the Kaggle late submission"
	@echo "make tables   - M7: regenerate all paper tables/figures from outputs/"
	@echo "make reproduce - M7: data -> splits -> E1..E6 -> tables -> paper PDF"
	@echo "make kaggle   - E1 fine-tuning -> E6 ensemble -> checked submission.csv + Kaggle notebook"
	@echo "make run      - whole pipeline, skipping data/splits and runs that already exist"
	@echo "make run-bg   - make run in the background (survives closing the terminal), log in outputs/run.log"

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

TILE ?= 448
embed-%:
	$(PY) -m src.embed --data $(DATA) --backbone $* --img-size $(TILE)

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

# ---- M3: E1 foundation-model benchmark (SPEC.md §6) ------------------------
EXP = $(PY) -m src.experiments run
e1-frozen:
	$(EXP) E1 --only frozen --data $(DATA)
e1-ft:
	$(EXP) E1 --only ft --data $(DATA)
table1:
	$(PY) -m src.analysis.tables E1 --ref frozen_dinov2_b_ridge --out paper/tables/table1_e1
e1: e1-frozen e1-ft table1

# ---- M4: E2 (RQ2) and E3 (RQ3) ablations ---------------------------------------
REF ?= E1/ft_dinov2_b
E2_RUNS = $(REF) $(notdir $(wildcard outputs/E2/*))
E3_RUNS = $(REF) $(notdir $(wildcard outputs/E3/*))
e2:
	$(EXP) E2 --data $(DATA)
	$(MAKE) table2
e3:
	$(EXP) E3 --data $(DATA)
	$(MAKE) table3
table2:
	$(PY) -m src.analysis.tables E2 --runs $(E2_RUNS) --ref $(REF) --out paper/tables/table2_e2
table3:
	$(PY) -m src.analysis.tables E3 --runs $(E3_RUNS) --ref $(REF) --out paper/tables/table3_e3

# ---- M5: E4 generalization (RQ4) and E5 analysis (RQ5) --------------------
E5_RUN ?= outputs/$(REF)
e4:
	$(EXP) E4 --data $(DATA)
	$(MAKE) table4
table4:
	$(PY) -m src.analysis.generalization --data $(DATA) --out paper/tables/table4_e4
e5:
	$(PY) -m src.analysis.errors $(E5_RUN) --data $(DATA) --out paper --tag e5_main
	$(PY) -m src.analysis.saliency $(E5_RUN) --data $(DATA) --target Dry_Dead_g --worst-csv paper/tables/e5_main_worst.csv --out paper/figures/e5_saliency_dead.pdf
	$(PY) -m src.analysis.saliency $(E5_RUN) --data $(DATA) --target Dry_Total_g --worst-csv paper/tables/e5_main_worst.csv --out paper/figures/e5_saliency_total.pdf

# ---- M6: E6 ensemble + offline inference / Kaggle -----------------------------
ENS ?= E1/ft_dinov2_b E1/ft_dinov3_b E1/ft_convnext_b E1/frozen_dinov2_b_ridge
e6:
	$(PY) -m src.ensemble --members $(ENS) --name ens_main
	$(PY) -m src.ensemble --members $(ENS) --name ens_main_nested --nested
	$(PY) -m src.analysis.tables E6 --runs $(ENS) E6/ens_main E6/ens_main_nested --ref $(word 1,$(ENS)) --out paper/tables/table6_e6
export:
	$(PY) -m src.export --members $(ENS) --data $(DATA) --out kaggle_export
submission: export
	$(PY) -m src.infer --export kaggle_export --data $(DATA) --out submission.csv
kaggle-notebook:
	$(PY) scripts/build_kaggle_notebook.py

# ---- M7: paper + reproducibility ------------------------------------------------
tables:
	$(PY) -m src.analysis.make_all --data $(DATA)
	-$(PY) -m src.analysis.saliency outputs/$(REF) --data $(DATA) --target Dry_Dead_g --worst-csv paper/tables/e5_main_worst.csv --out paper/figures/e5_saliency_dead.pdf
docx:
	$(PY) scripts/build_docx.py
check-paper:
	-$(PY) .claude/skills/write-paper/scripts/check_paper.py paper/
paper: tables
	cd paper && if command -v latexmk >/dev/null; then latexmk -pdf -interaction=nonstopmode main.tex; else tectonic main.tex; fi
reproduce: data splits e1 e2 e3 e4 e6 tables paper

$(DATA)/train.csv:
	$(MAKE) data
$(SPLIT): $(DATA)/train.csv
	$(MAKE) splits
kaggle: $(SPLIT) e1-ft table1 e6 submission kaggle-notebook
	$(PY) .claude/skills/kaggle-submit/scripts/check_submission.py submission.csv $(DATA)/test.csv
run: kaggle e1-frozen e2 e3 e4 e5 tables paper
run-bg:
	@mkdir -p outputs
	nohup caffeinate -is $(MAKE) run > outputs/run.log 2>&1 &
	@echo "started; follow with: tail -f outputs/run.log"
