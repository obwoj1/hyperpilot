.PHONY: help install dev test lint fmt app api smoke experiments clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## install runtime dependencies
	pip install -r requirements.txt

dev:  ## install dev dependencies and the package in editable mode
	pip install -r requirements-dev.txt && pip install -e .

test:  ## run the test suite
	pytest

lint:  ## check formatting and lint rules
	ruff check . && ruff format --check .

fmt:  ## auto-format
	ruff format . && ruff check --fix .

app:  ## run the Streamlit UI
	streamlit run app/main.py

api:  ## run the prediction API
	uvicorn hyperpilot.serve.api:app --reload

smoke:  ## quick end-to-end study, no credentials needed
	python -m hyperpilot.cli run --dataset breast_cancer --model logistic_regression \
		--strategy random --trials 5 --folds 2 --local-store --promote

experiments:  ## the full headline comparison (needs ANTHROPIC_API_KEY)
	scripts/run_experiments.sh

clean:  ## remove generated artifacts and caches
	rm -rf artifacts/store artifacts/registry .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
