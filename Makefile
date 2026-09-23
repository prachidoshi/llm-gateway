.PHONY: dev test up down

dev:
	uvicorn app.main:app --reload

test:
	pytest -q

up:
	docker compose up -d

down:
	docker compose down
