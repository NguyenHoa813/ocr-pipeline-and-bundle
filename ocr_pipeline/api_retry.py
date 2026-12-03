"""Rate-limit pacing and bounded retries for external API requests."""

import logging
import time
from collections.abc import Callable
from typing import TypeVar


_LOGGER = logging.getLogger("ocr_pipeline.steps.step4_ocr_pages.api_retry")
_T = TypeVar("_T")


def _status_code(error: Exception) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if type(candidate) is int:
            return candidate
    return None


class APIRequestPolicy:
    """Space successive requests and retry provider-reported HTTP 429 errors."""

    def __init__(self) -> None:
        self._has_requested = False

    def call(
        self,
        request: Callable[[], _T],
        errors: tuple[type[Exception], ...],
        provider: str,
    ) -> _T:
        if self._has_requested:
            time.sleep(10)
        self._has_requested = True
        for attempt in range(4):
            try:
                return request()
            except errors as exc:
                if _status_code(exc) != 429 or attempt == 3:
                    raise
                delay = 10 * (2 ** attempt)
                _LOGGER.warning(
                    "%s API returned HTTP 429; retry %d/3 in %d seconds.",
                    provider, attempt + 1, delay,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")
