.PHONY: help install lint fmt test cov demo analyze taxonomy fixtures target check clean

VENV ?= .venv
PY   ?= $(VENV)/bin/python
PBD  ?= $(VENV)/bin/pbd
RUNS ?= runs

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the venv and install with dev, mcp and claude extras
	uv venv $(VENV)
	uv pip install -e ".[dev,mcp]"

lint: ## Lint and check formatting
	$(VENV)/bin/ruff check .
	$(VENV)/bin/ruff format --check .

fmt: ## Format and auto-fix
	$(VENV)/bin/ruff format .
	$(VENV)/bin/ruff check --fix .

test: ## Run the test suite
	$(VENV)/bin/pytest

cov: ## Run the test suite with coverage
	$(VENV)/bin/pytest --cov --cov-report=term-missing

demo: ## Three arms x three seeds on the simulated backend (not a result)
	$(PBD) matrix --config configs/simulated.yaml --arms fixed,agent,random \
		--seeds 0,1,2 --runs-dir $(RUNS) --quiet

analyze: ## Build the results table from $(RUNS)
	$(PBD) analyze --runs-dir $(RUNS)

taxonomy: ## Classify the decision logs in $(RUNS)
	$(PBD) taxonomy --runs-dir $(RUNS)

fixtures: ## Regenerate the committed structure fixtures
	$(PY) scripts/make_fixtures.py

target: ## Fetch and prepare the real target (2VSM), re-deriving the hotspots
	$(PY) scripts/fetch_target.py

CONFIG ?= configs/nipah_g_cropped.yaml

check: ## Readiness and budget pre-flight for $(CONFIG)
	-$(PBD) check --config $(CONFIG)
	$(PBD) preflight --config $(CONFIG)

clean: ## Remove local run output and caches
	rm -rf $(RUNS) ci-runs ci-runs-mcp counterfactuals .pytest_cache .ruff_cache .coverage
	rm -f readiness.json full.json cropped.json
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
