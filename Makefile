SHELL := /bin/bash
COMPOSE := docker compose
ACTIVE := $(shell cat .active_config 2>/dev/null || echo baseline)
CONFIG ?= $(ACTIVE)
CONCURRENCY ?= 4
REQUESTS ?= 10
ATTEMPTS ?= 1
CASES ?= eval
ONLY ?=
AS ?= alice
RUN := $(COMPOSE) --profile tools run --rm -T runner

.PHONY: env build up health seed test test-live eval load load-all switch rollback down clean chat compare \
	release-check release-check-live demo doc-update-demo traces stats reindex-memory validate

env:
	@python3 scripts/gen_env.py

build: env
	$(COMPOSE) --profile tools build

up: env
	APP_CONFIG=$(ACTIVE) $(COMPOSE) up -d --build --wait postgres qdrant jaeger domain app
	@echo "app: http://localhost:18000  traces: http://localhost:26686  config: $(ACTIVE)"

health:
	$(RUN) python -m scripts.health

seed:
	$(RUN) python -m scripts.seed

validate:
	python3 tools/validate_data.py

test:
	$(COMPOSE) up -d --wait postgres qdrant domain
	$(RUN) env LLM_API_KEY= pytest -q -p no:cacheprovider tests

test-live:
	$(RUN) python -m evals.run_eval --config $(CONFIG) --attempts 1 --cases own --only own-01,own-04,own-07,own-10,own-11 --tag live

eval: switch
	$(RUN) python -m evals.run_eval --config $(CONFIG) --attempts $(ATTEMPTS) --cases $(CASES) $(if $(ONLY),--only $(ONLY),)

load: switch
	$(RUN) python -m evals.load --config $(CONFIG) --concurrency $(CONCURRENCY) --requests $(REQUESTS)

load-all: switch
	for c in 1 4; do $(RUN) python -m evals.load --config $(CONFIG) --concurrency $$c --requests $(REQUESTS) || exit 1; done

switch:
	@echo $(CONFIG) > .active_config
	APP_CONFIG=$(CONFIG) $(COMPOSE) up -d --wait app
	$(RUN) python -m scripts.health --expect-config $(CONFIG)

rollback:
	$(MAKE) switch CONFIG=baseline

compare:
	$(RUN) python -m evals.summarize
	$(RUN) python -m scripts.case_table

release-check:
	$(MAKE) test
	$(RUN) python -m evals.release_gate

release-check-live:
	$(MAKE) test-live CONFIG=$(CONFIG)

demo:
	$(RUN) python -m scripts.demo --part a
	$(MAKE) switch CONFIG=candidate
	$(RUN) python -m scripts.demo --part b
	$(MAKE) switch CONFIG=baseline
	$(RUN) python -m scripts.demo --part c

doc-update-demo:
	$(RUN) python -m scripts.doc_update_demo

traces:
	$(RUN) python -m scripts.evidence

stats:
	$(RUN) python -m scripts.stats

reindex-memory:
	$(RUN) python -c "import httpx,os; print(httpx.post('http://app:8000/admin/memory/rebuild', headers={'Authorization': 'Bearer '+os.environ['ADMIN_TOKEN']}, timeout=120).json())"

chat:
	$(COMPOSE) --profile tools run --rm runner python -m nimbus.cli --user $(AS)

down:
	$(COMPOSE) --profile tools down

clean:
	$(COMPOSE) --profile tools down -v --remove-orphans
	rm -f .active_config
