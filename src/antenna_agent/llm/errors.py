"""LLM client error types (never include secrets)."""

from __future__ import annotations


class LLMError(RuntimeError):
    """Base LLM error; message must be redacted."""

    def __init__(self, message: str, *, http_attempts: int | None = None) -> None:
        super().__init__(message)
        self.http_attempts = http_attempts


class LLMConfigError(LLMError):
    pass


class LLMAuthError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    """Request timed out; billing may already have occurred (usage unknown)."""

    def __init__(
        self,
        message: str,
        *,
        request_attempted: bool = True,
        http_attempts: int | None = None,
    ) -> None:
        super().__init__(message, http_attempts=http_attempts)
        self.request_attempted = request_attempted


class LLMHTTPError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        http_attempts: int | None = None,
    ) -> None:
        super().__init__(message, http_attempts=http_attempts)
        self.status_code = status_code


class LLMResponseError(LLMError):
    pass
