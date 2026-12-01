# All targets run offline once `make setup` has installed the locked dependencies.
UV ?= uv
RUN = $(UV) run --frozen --all-extras
export KGE_CLOCK ?= system

.PHONY: setup test lint typecheck check demo qa report repro clean

setup:
	$(UV) sync --frozen --all-extras

test:
	$(RUN) pytest -q

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

typecheck:
	$(RUN) mypy src

check: lint typecheck test

demo:
	$(RUN) kge demo --db build/demo.db

qa: demo
	# the demo ends by migrating to ontology v2, so that is the ontology its database uses
	$(RUN) kge --db build/demo.db --ontology fixtures/ontology/base_v2.yaml qa

report: demo
	$(RUN) kge --db build/demo.db --ontology fixtures/ontology/base_v2.yaml report --out build/report.html

# Runs the reference scenario twice and requires byte-identical output.
repro:
	@mkdir -p build
	$(RUN) kge demo --db :memory: > build/demo_run1.txt
	$(RUN) kge demo --db :memory: > build/demo_run2.txt
	diff build/demo_run1.txt build/demo_run2.txt && echo "reproducible: outputs are identical"
	$(RUN) kge demo --db build/repro1.db > /dev/null
	$(RUN) kge demo --db build/repro2.db > /dev/null
	$(RUN) kge --db build/repro1.db --ontology fixtures/ontology/base_v2.yaml report --out build/report_run1.html
	$(RUN) kge --db build/repro2.db --ontology fixtures/ontology/base_v2.yaml report --out build/report_run2.html
	cmp build/report_run1.html build/report_run2.html && echo "reproducible: reports are identical"

clean:
	rm -rf build .pytest_cache .mypy_cache .ruff_cache
