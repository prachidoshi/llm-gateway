"""How provider failures become gateway responses.

Rule of thumb: if the caller can fix it, pass the provider's answer through;
if the gateway or the provider is at fault, return a 5xx.

| What happened                                  | Gateway returns          |
| ---------------------------------------------- | ------------------------ |
| Provider rejects the request (400/404/413/422) | same status, same body   |
| Provider rate-limits (429)                     | 429 (+ Retry-After)      |
| Provider rejects the gateway's key (401/403)   | 502 (gateway misconfig)  |
| Provider fails (5xx)                           | 502                      |
| Provider unreachable                           | 502                      |
| Provider too slow                              | 504                      |

Error bodies use OpenAI's shape, {"error": {"message", "type", ...}}, so
OpenAI SDK clients can read them.
"""

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from app.providers import ProviderError


def error_status_and_type(exc: ProviderError) -> tuple[int, str]:
    if exc.kind == "timeout":
        return 504, "upstream_timeout"
    if exc.kind == "connection":
        return 502, "upstream_unavailable"

    status = exc.status_code or 502
    if status in (401, 403):
        return 502, "upstream_auth_error"
    if status == 429:
        return 429, "rate_limit_exceeded"
    if 400 <= status < 500:
        return status, "invalid_request_error"
    return 502, "upstream_error"


def error_body(exc: ProviderError) -> dict[str, Any]:
    status, error_type = error_status_and_type(exc)
    upstream = exc.status_code
    passthrough = upstream is not None and status == upstream and status < 500
    if passthrough and exc.body and "error" in exc.body:
        # The caller can fix this: give them the provider's own explanation.
        return exc.body

    error: dict[str, Any] = {
        "message": exc.message,
        "type": error_type,
        "provider": exc.provider,
    }
    if upstream is not None:
        error["upstream_status"] = upstream
    return {"error": error}


async def provider_error_handler(request: Request, exc: ProviderError) -> JSONResponse:
    status, _ = error_status_and_type(exc)
    headers = {"Retry-After": exc.retry_after} if status == 429 and exc.retry_after else None
    return JSONResponse(status_code=status, content=error_body(exc), headers=headers)
