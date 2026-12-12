"""HTTP transport for sandboxed runtime operations."""

import json
import math
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        # Keep credentials and request data on the configured origin.
        return None


class RuntimeUnavailable(RuntimeError):
    """The worker or its connection is no longer available."""


class HTTPRuntime:
    """Call JSON endpoints with GET or POST, using only the supplied headers.

    GET requests retry transient failures. POST requests are sent once unless
    retry_post is enabled. Retried POSTs must be idempotent or carry a
    server-enforced idempotency key.
    """

    def __init__(self, url, *, headers=None, retry_post=False,
                 timeout=120, retries=3):
        parts = urlsplit(url)
        if (
            (
                parts.scheme != "https"
                and not (
                    parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
                )
            )
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
        ):
            raise ValueError("runtime endpoint requires HTTPS or loopback HTTP")
        self.url = url.rstrip("/")
        if type(retries) is not int or retries < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid retry count or timeout")
        self.headers = dict(headers or {})
        self.retry_post = retry_post
        self.timeout = timeout
        self.retries = retries
        self.client = build_opener(NoRedirect())

    def call(self, route, payload=None):
        request = Request(
            self.url + "/" + route,
            headers={"Content-Type": "application/json", **self.headers},
            data=json.dumps(payload).encode() if payload is not None else None,
        )
        retries = self.retries if payload is None or self.retry_post else 0
        for attempt in range(retries + 1):
            try:
                with self.client.open(request, timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as exc:
                exc.close()
                if exc.code in (401, 403, 404, 410):
                    raise RuntimeUnavailable(f"runtime {route} returned HTTP {exc.code}") from None
                if exc.code < 500 and exc.code not in (408, 429):
                    raise RuntimeError(f"runtime {route} returned HTTP {exc.code}") from None
                if attempt == retries:
                    raise RuntimeUnavailable(f"runtime {route} returned HTTP {exc.code}") from None
            except (URLError, HTTPException, OSError):
                if attempt == retries:
                    raise RuntimeUnavailable(f"runtime unavailable at {self.url}") from None
            time.sleep(2**attempt)
