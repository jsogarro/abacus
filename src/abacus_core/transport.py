"""Injectable HTTP, credential and UTC-clock seams with a lazy Requests adapter.

The adapter performs one request. Retry/paging policy and provider decoding
belong to the ALFRED client. Importing this module reads no keys or environment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from abacus_core.types import checked_timeout

__all__ = [
    "QueryParams", "HTTPResponse", "HTTPTransport", "KeyProvider", "UTCClock",
    "ResponseData", "TransportError", "RequestsTransport",
]

type QueryParams = Mapping[str, str | int]


class HTTPResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def content(self) -> bytes: ...


class HTTPTransport(Protocol):
    def get(self, url: str, *, params: QueryParams, timeout: float) -> HTTPResponse: ...


class KeyProvider(Protocol):
    def __call__(self) -> str: ...


class UTCClock(Protocol):
    """Return an aware UTC retrieval instant, never an inferred release time."""

    def __call__(self) -> datetime: ...


@dataclass(frozen=True, slots=True)
class ResponseData:
    """Detached provider body bytes/status, without authenticated URL state.

    These are the entity bytes returned by Requests after HTTP content decoding;
    no text re-encoding occurs. Call decode_json(content) explicitly for strict
    UTF-8/JSON parsing. HTTP headers and compressed on-the-wire bytes are not kept.
    """

    status_code: int
    content: bytes

    def __post_init__(self) -> None:
        if type(self.status_code) is not int or not 100 <= self.status_code <= 599:
            raise ValueError("HTTP response status must be an integer from 100 to 599.")
        if type(self.content) is not bytes:
            raise ValueError("HTTP response content must be bytes.")


class TransportError(RuntimeError):
    """Sanitized transport failure; no original request/exception is retained."""

    def __init__(self, *, retryable: bool) -> None:
        self.retryable = retryable
        super().__init__("HTTP transport failed.")


class RequestsTransport:
    """Use Requests only on get(); inject any HTTPTransport for offline callers."""

    def get(self, url: str, *, params: QueryParams, timeout: float) -> HTTPResponse:
        timeout = checked_timeout(timeout)
        try:
            import requests
        except ModuleNotFoundError as error:
            if error.name != "requests":
                raise
        else:
            try:
                response = requests.get(url, params=params, timeout=timeout)
                return ResponseData(response.status_code, response.content)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                retryable = True
            except Exception:
                # Unknown SDK failures can include authenticated URLs too. This
                # boundary translates the failure; it never returns fallback data.
                retryable = False
            raise TransportError(retryable=retryable) from None
        raise ImportError("RequestsTransport requires Requests; install 'requests==2.32.5'.")
