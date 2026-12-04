PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; else echo python; fi)
IMAGE_NAME ?= yubi-mm-agent

.PHONY: run test bench docker-build docker-run clean

run:
	$(PYTHON) -m src.main --with-tests

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) -m src.main --mode bench

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm $(IMAGE_NAME)

clean:
	rm -rf .pytest_cache .hypothesis __pycache__ src/__pycache__ tests/__pycache__
