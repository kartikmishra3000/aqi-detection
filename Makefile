VENV ?= .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

ifeq ($(OS),Windows_NT)
	PYTHON = $(VENV)/Scripts/python.exe
	PIP = $(VENV)/Scripts/pip.exe
endif

.PHONY: install train run-api run-ui test lint clean

install:
	python -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

train:
	$(PYTHON) src/train_model.py

run-api:
	$(PYTHON) -m uvicorn src.api.main:app --reload --port 8000

run-ui:
	$(PYTHON) -m streamlit run frontend/streamlit_app.py

test:
	$(PYTHON) -m pytest

clean:
	rm -rf $(VENV) .pytest_cache __pycache__ models/*.joblib


