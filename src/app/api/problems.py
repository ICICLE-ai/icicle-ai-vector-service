"""Error rendering.

v2 (and everything outside /v1) answers with RFC 9457 ``application/problem+json``.
/v1 keeps its original ``{"detail": "..."}`` shape, plus an additive ``code``.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..core.errors import ServiceError
from ..core.logging import request_id_var

logger = logging.getLogger(__name__)

PROBLEM_TYPE = "https://github.com/ICICLE-ai/icicle-ai-vector-service/blob/main/docs/api.md#"


class FieldError(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class Problem(BaseModel):
    """RFC 9457 problem details, plus a stable ``code`` and field ``errors``."""

    type: str
    title: str
    status: int
    detail: str
    code: str
    instance: str | None = None
    request_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    errors: list[FieldError] | None = None


def _is_v1(request: Request) -> bool:
    return request.url.path.startswith("/v1/") or request.url.path == "/v1"


def _problem(
    request: Request,
    status: int,
    code: str,
    title: str,
    detail: str,
    context: dict[str, Any] | None = None,
    errors: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = Problem(
        type=PROBLEM_TYPE + code,
        title=title,
        status=status,
        detail=detail,
        code=code,
        instance=request.url.path,
        request_id=request_id_var.get(),
        context=context or {},
        errors=[FieldError(**e) for e in errors] if errors is not None else None,
    ).model_dump(exclude_none=True)
    return JSONResponse(body, status_code=status, media_type="application/problem+json", headers=headers)


def _validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    return [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
        for e in exc.errors()
    ]


def install(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError) -> JSONResponse:
        if exc.status >= 500:
            logger.warning("Service error %s (%d)", exc.code, exc.status)
        if _is_v1(request):
            return JSONResponse({"detail": exc.detail, "code": exc.code}, status_code=exc.status)
        return _problem(request, exc.status, exc.code, exc.title, exc.detail, exc.context)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        if _is_v1(request):
            return await request_validation_exception_handler(request, exc)
        errors = _validation_errors(exc)
        first = errors[0] if errors else {"loc": [], "msg": "Invalid request."}
        where = ".".join(str(p) for p in first["loc"] if p != "body") or "request"
        return _problem(
            request,
            422,
            "validation_error",
            "Request validation failed",
            f"{where}: {first['msg']}",
            errors=errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if _is_v1(request):
            return await http_exception_handler(request, exc)
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _problem(
            request, exc.status_code, code, str(exc.detail), str(exc.detail), headers=exc.headers
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled %s", type(exc).__name__, exc_info=exc)
        detail = "An unexpected error occurred. Quote the request id when reporting it."
        if _is_v1(request):
            return JSONResponse({"detail": detail, "code": "internal_error"}, status_code=500)
        return _problem(request, 500, "internal_error", "Internal error", detail)
