import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings
from app.providers import Provider, ProviderError, get_provider
from app.schemas import ChatCompletionRequest

router = APIRouter(tags=["chat"])


# Declaring the key as a bearer security scheme (instead of reading the
# Authorization header by hand) gives /docs a working "Authorize" button.
# auto_error=False lets us return our own 401 messages.
bearer = HTTPBearer(auto_error=False, description="Gateway API key, e.g. dev-local-key")


def require_api_key(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Missing bearer API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if credentials.credentials not in settings.valid_api_keys:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def _upstream_error(exc: ProviderError) -> HTTPException:
    # Basic mapping for now; finer-grained error handling comes later.
    return HTTPException(status_code=502, detail=f"Upstream provider error: {exc}")


async def _relay(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Send the already-received first chunk, then the rest as it arrives.

    Once streaming has started the 200 status is already sent, so a failure
    here is reported the way OpenAI does it: a final SSE `error` event.
    """
    yield first
    try:
        async for chunk in rest:
            yield chunk
    except ProviderError as exc:
        error = {"error": {"message": str(exc), "type": "upstream_error"}}
        yield f"data: {json.dumps(error)}\n\n".encode()


@router.post("/v1/chat/completions", response_model=None)
async def create_chat_completion(
    request: ChatCompletionRequest,
    _api_key: Annotated[str, Depends(require_api_key)],
    provider: Annotated[Provider, Depends(get_provider)],
) -> dict[str, Any] | StreamingResponse:
    if request.stream:
        chunks = provider.stream_chat(request)
        try:
            # Wait for the first chunk before answering, so errors that happen
            # up front (bad model, provider down) still get a proper status code.
            first = await anext(chunks)
        except StopAsyncIteration:
            first = b""
        except ProviderError as exc:
            raise _upstream_error(exc) from exc
        return StreamingResponse(
            _relay(first, chunks),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        # Passthrough: the provider's OpenAI-format response is returned unchanged.
        return await provider.chat(request)
    except ProviderError as exc:
        raise _upstream_error(exc) from exc
