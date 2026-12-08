"""Logging: UTC ISO-8601 timestamps, request ids, and no user information.

Policy: logs carry request id, route template, status, timings and the scope
(personal/shared) — never usernames, tenant ids, collection names, query text,
vectors or client IPs. A redaction filter scrubs physical collection names
(which embed a username) from any message as a last line of defence.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Personal physical names: <slug>_<12 hex>__<collection>.
_NAMESPACE_RE = re.compile(r"\b[a-z0-9_]*_[0-9a-f]{12}__[a-z0-9_]*")


def _timestamp(record: logging.LogRecord) -> str:
    moment = datetime.fromtimestamp(record.created, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        if record.args:
            try:
                record.msg = record.getMessage()
                record.args = None
            except Exception:  # pragma: no cover - malformed log call
                return True
        if isinstance(record.msg, str):
            record.msg = _NAMESPACE_RE.sub("<redacted>", record.msg)
        return True


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = (
            f"{_timestamp(record)} {record.levelname} [{record.name}] "
            f"rid={getattr(record, 'request_id', '-')} {record.getMessage()}"
        )
        if record.exc_info:
            line += "\n" + _NAMESPACE_RE.sub("<redacted>", self.formatException(record.exc_info))
        return line


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": _timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "msg": record.getMessage(),
        }
        for key in ("method", "route", "status", "duration_ms", "scope"):
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        if record.exc_info:
            entry["exc"] = _NAMESPACE_RE.sub("<redacted>", self.formatException(record.exc_info))
        return json.dumps(entry, separators=(",", ":"))


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    handler = logging.StreamHandler()
    handler.addFilter(_ContextFilter())
    handler.setFormatter(_JsonFormatter() if fmt == "json" else _TextFormatter())

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)

    # HTTP client logs include request URLs, which contain physical collection names.
    for noisy in ("httpx", "httpcore", "urllib3", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Our middleware writes the access log; uvicorn's includes client IPs and raw paths.
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True
