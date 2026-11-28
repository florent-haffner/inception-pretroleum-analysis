PROJECT     := inception-petroleum-analysis
ENV_DIR     := env
VENV        := .venv
RUN         := uv run --locked
IMAGE       := $(PROJECT)
MODEL_DIR   := $(CURDIR)/model

.DEFAULT_GOAL := help
.PHONY: help venv venv-dev test test-slow test-all run docker-build docker-run clean clean-models

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

## --- Local Python (uv) ----------------------------------------------------
# Python version: .python-version; dependencies: pyproject.toml, locked in uv.lock.

venv: ## Create or sync .venv with the runtime dependencies (uv sync)
	uv sync --locked --no-dev

venv-dev: ## Create or sync .venv with the runtime and test dependencies
	uv sync --locked

run: ## Train/evaluate the models with the local .venv
	$(RUN) --no-dev python -m scripts.models-calibration

test: ## Run the fast tests (synthetic data, ~1 min)
	$(RUN) python -m pytest tests -m "not slow"

test-slow: ## Run the short trainings on the real dataset
	$(RUN) python -m pytest tests -m slow

# Two pytest processes: the real-data trainings start with a fresh TensorFlow
test-all: test test-slow ## Run all tests (fast, then slow in a separate process)

## --- Docker ----------------------------------------------------------------

docker-build: ## Build the Docker image (CPU)
	docker build -f $(ENV_DIR)/Dockerfile -t $(IMAGE) .

docker-run: ## Run the pipeline in Docker; weights are kept in ./model
	mkdir -p $(MODEL_DIR)
	docker run -it --rm --user "$$(id -u):$$(id -g)" -v $(MODEL_DIR):/app/model $(IMAGE)

## --- Cleaning --------------------------------------------------------------

clean: ## Remove caches and the local virtualenv
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf $(VENV)

clean-models: ## Remove trained model weights
	rm -rf $(MODEL_DIR)
