PY ?= ./venv/bin/python
DATA ?= data

.PHONY: help venv test data splits

help:
	@echo "make venv    - create venv/ and install requirements"
	@echo "make test    - run unit tests (synthetic data)"
	@echo "make data    - download Kaggle data into $(DATA)/ (rules must be accepted)"
	@echo "make splits  - build S1/S2 fold files in $(DATA)/splits/"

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
