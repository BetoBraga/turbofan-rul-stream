.PHONY: install lint test check data train benchmark simulate up down

install:
	pip install -e ".[dev,deep]"

lint:
	ruff check src tests && ruff format --check src tests && mypy src

test:
	pytest -m "not kafka and not network"

check: lint test

data:
	rulstream download

train:
	rulstream train --subset FD001

benchmark:
	rulstream benchmark

simulate: train
	rulstream simulate --bundle artifacts/FD001.pkl --split val

up:
	docker compose up --build -d && echo "Grafana http://localhost:3000  Console http://localhost:8080"

down:
	docker compose down -v
