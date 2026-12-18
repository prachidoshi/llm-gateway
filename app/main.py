from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.errors import provider_error_handler
from app.providers import ProviderError, build_provider
from app.routers import chat


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.provider = build_provider()
    yield
    await app.state.provider.aclose()


app = FastAPI(
    title="LLM Gateway",
    description="Multi-provider LLM gateway with routing, caching, and cost/latency observability.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_exception_handler(ProviderError, provider_error_handler)
app.include_router(chat.router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
