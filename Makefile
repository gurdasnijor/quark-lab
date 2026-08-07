.PHONY: setup probe test lint run bench tune

MODEL ?= Overworld/Waypoint-1.5-1B-360P

setup:
	uv sync --all-groups

probe:
	uv run quark-lab probe

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

run:
	uv run quark-lab play $(if $(SEED),"$(SEED)",) --model "$(MODEL)"

bench:
	uv run quark-lab bench $(if $(SEED),"$(SEED)",) --model "$(MODEL)" --engine-mode sync

tune:
	uv run quark-lab bench $(if $(SEED),"$(SEED)",) --model "$(MODEL)" --engine-mode both
