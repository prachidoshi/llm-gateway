from fastapi import APIRouter, Depends, Header, HTTPException

from app.config import settings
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
def create_chat_completion(request: ChatCompletionRequest, _api_key: str = Depends(require_api_key)):
    # Provider routing, fallback, caching, and cost tracking land in later phases.
    raise HTTPException(
        status_code=501,
        detail=f"Request validated for model='{request.model}'. Provider routing not implemented yet (Phase 1).",
    )
