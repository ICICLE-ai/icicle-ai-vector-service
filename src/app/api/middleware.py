"""Pure-ASGI request middleware: request id, Server-Timing, access log.

The access log records method, route *template*, status, duration and scope —
never raw paths (they contain collection names), query strings or client IPs.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..core import context
from ..core.logging import request_id_var

access_log = logging.getLogger("app.access")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def route_template(scope: Scope) -> str:
    """``/v1/collections/{collection}`` rather than the raw path, which holds user data."""
    if scope.get("route") is None:
        return "<unmatched>"
    params = {str(v): k for k, v in (scope.get("path_params") or {}).items()}
    return "/".join(
        "{" + params[seg] + "}" if seg in params else seg for seg in scope["path"].split("/")
    )


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        state = context.start_request()
        began = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers") or [])
                headers.append((b"x-request-id", request_id.encode()))
                total = (time.perf_counter() - began) * 1000
                parts = [f"{name};dur={ms:.1f}" for name, ms in state.timings]
                parts.append(f"total;dur={total:.1f}")
                headers.append((b"server-timing", ", ".join(parts).encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = route_template(scope)
            duration = round((time.perf_counter() - began) * 1000, 1)
            access_log.info(
                "%s %s %d %.1fms scope=%s",
                scope["method"],
                route,
                status_code,
                duration,
                state.scope or "-",
                extra={
                    "method": scope["method"],
                    "route": route,
                    "status": status_code,
                    "duration_ms": duration,
                    "scope": state.scope,
                },
            )
            request_id_var.reset(token)
