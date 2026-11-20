"""Injectable HTTP transport for DeepSeek client tests and live calls."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class TransportResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class Transport(Protocol):
    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        ...


@dataclass
class ScriptedTransport:
    """Queue of canned responses for offline protocol tests (not live DeepSeek)."""

    responses: list[TransportResponse | Exception] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        # Record redacted headers only.
        safe_headers = {
            k: ("<redacted>" if k.lower() == "authorization" else v)
            for k, v in headers.items()
        }
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": safe_headers,
                "body": body.decode("utf-8"),
                "timeout": timeout,
            }
        )
        if not self.responses:
            raise RuntimeError("ScriptedTransport has no remaining responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class UrllibTransport:
    """Stdlib HTTPS transport for live mode."""

    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> TransportResponse:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                hdrs = {k: v for k, v in resp.headers.items()}
                return TransportResponse(status_code=int(resp.status), headers=hdrs, body=raw)
        except urllib.error.HTTPError as exc:
            raw = exc.read() if hasattr(exc, "read") else b""
            hdrs = {k: v for k, v in (exc.headers.items() if exc.headers else [])}
            return TransportResponse(status_code=int(exc.code), headers=hdrs, body=raw)
