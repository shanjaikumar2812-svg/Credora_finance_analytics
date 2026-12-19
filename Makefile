PYTHON ?= python
PIP ?= pip

.PHONY: install db load features train score dashboard test all clean

install:
	$(PIP) install -r requirements.txt

db:
	$(PYTHON) -m src.data_load --init-db

load:
	$(PYTHON) -m src.data_load --load

features:
	$(PYTHON) -m src.features

train:
	$(PYTHON) -m src.train

score:
	$(PYTHON) -m src.risk_score

dashboard:
	streamlit run dashboard/app.py

test:
	pytest -v tests/

all:
	$(PYTHON) -m src.pipeline
	pytest -v tests/

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
