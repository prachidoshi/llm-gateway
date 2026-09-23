from fastapi import FastAPI

from app.routers import chat

app = FastAPI(
    title="LLM Gateway",
    description="Multi-provider LLM gateway with routing, caching, and cost/latency observability.",
    version="0.1.0",
)

app.include_router(chat.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
