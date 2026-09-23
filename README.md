# LLM Gateway

A multi-provider LLM gateway built with FastAPI — request routing across OpenAI/Anthropic/local models, automatic fallback, prompt caching, and cost/latency observability via Kafka + Prometheus + Grafana.

## Why

Most LLM app demos stop at "call one provider's API." This project treats an LLM gateway like the infrastructure component it actually is in production: multi-provider routing with fallback, cost accounting, rate limiting, and real observability — the same concerns you'd apply to any distributed backend service.

## Architecture

![Architecture diagram](docs/architecture-diagram.png)

- **FastAPI Gateway** — auth, routing, retry/fallback, cost calculation
- **Redis** — prompt cache + per-key rate limiting
- **Model Providers** — pluggable adapters (OpenAI, Anthropic, local Ollama)
- **Kafka/Redpanda** — async event stream of every request (tokens, cost, latency, provider, status)
- **Postgres** — durable cost & usage log, populated by a Kafka consumer
- **Prometheus + Grafana** — real-time latency/cost/cache-hit dashboards

## Status

This project is being built in phases (see [issues](../../issues) / commit history for progress):

- [x] **Phase 0** — project scaffold, OpenAI-compatible request schema, docker-compose stack, CI
- [ ] **Phase 1** — single-provider (OpenAI) passthrough
- [ ] **Phase 2** — multi-provider routing, fallback/retry, cost tracking, Kafka event emission
- [ ] **Phase 3** — Kafka consumer → Postgres, Prometheus metrics, Grafana dashboards, Redis caching
- [ ] **Phase 4** — rate limiting, load testing, deployed demo

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # fill in provider API keys as phases land

make up      # start Redis/Postgres/Redpanda/Prometheus/Grafana
make dev     # run the gateway at http://localhost:8000
make test    # run the test suite
```

Try it:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}'
```

(Returns `501` until Phase 1 wires up a real provider — the point right now is that the request is validated against an OpenAI-compatible schema and auth is enforced.)

## License

MIT
