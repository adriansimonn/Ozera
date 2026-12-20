"""Utility for sanitizing error messages returned to clients."""

import os

_IS_PRODUCTION = os.getenv("APP_ENV", "development") == "production"


def safe_detail(error: Exception, fallback: str = "An internal error occurred") -> str:
    """Return error detail safe for HTTP responses.

    In production, returns the generic fallback to avoid leaking internals.
    In development, returns str(e) for easier debugging.
    """
    if _IS_PRODUCTION:
        return fallback
    return str(error)


class CodedError(Exception):
    """
    A refusal the frontend tells apart by `code`: the response's `detail` stays a string, with
    `code` (and anything in `extra`) beside it (api/main.py renders it).
    """

    def __init__(self, status_code: int, code: str, detail: str, **extra):
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.extra = extra
