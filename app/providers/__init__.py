from fastapi import Request

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.providers.openai_compatible import OpenAICompatibleProvider

__all__ = [
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "build_provider",
    "get_provider",
]


def build_provider() -> Provider:
    return OpenAICompatibleProvider(
        name=settings.provider_name,
        base_url=settings.provider_base_url,
        api_key=settings.provider_api_key,
        timeout_s=settings.provider_timeout_s,
        connect_timeout_s=settings.provider_connect_timeout_s,
    )


def get_provider(request: Request) -> Provider:
    """FastAPI dependency: the provider created at startup (tests override this)."""
    return request.app.state.provider
