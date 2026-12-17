from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, HTTPException

from app.config import settings
from app.providers import Provider, ProviderError, get_provider
from app.schemas import ChatCompletionRequest

router = APIRouter(tags=["chat"])


def require_api_key(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer API key")
    key = authorization.removeprefix("Bearer ").strip()
    if key not in settings.valid_api_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return key


@router.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    _api_key: Annotated[str, Depends(require_api_key)],
    provider: Annotated[Provider, Depends(get_provider)],
) -> dict[str, Any]:
    if request.stream:
        raise HTTPException(status_code=501, detail="Streaming is not supported yet.")

    try:
        # Passthrough: the provider's OpenAI-format response is returned unchanged.
        return await provider.chat(request)
    except ProviderError as exc:
        # Basic mapping for now; finer-grained error handling comes later.
        raise HTTPException(
            status_code=502, detail=f"Upstream provider error: {exc}"
        ) from exc
