"""Log format and the no-user-information policy."""

import json
import logging
import re

from src.app.core import logging as app_logging

ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")


def capture(fmt: str, message: str, *args, **extra) -> str:
    handler_formatter = app_logging._JsonFormatter() if fmt == "json" else app_logging._TextFormatter()
    record = logging.LogRecord("t", logging.INFO, __file__, 1, message, args, None)
    for k, v in extra.items():
        setattr(record, k, v)
    app_logging._ContextFilter().filter(record)
    return handler_formatter.format(record)


def test_text_lines_start_with_an_iso_utc_timestamp():
    assert ISO_UTC.match(capture("text", "hello"))


def test_json_lines_carry_timestamp_and_request_id():
    token = app_logging.request_id_var.set("rid-1")
    try:
        entry = json.loads(capture("json", "hello", route="/v2/search", status=200))
    finally:
        app_logging.request_id_var.reset(token)
    assert ISO_UTC.match(entry["ts"])
    assert entry["request_id"] == "rid-1"
    assert entry["route"] == "/v2/search" and entry["status"] == 200


def test_physical_collection_names_are_redacted():
    line = capture("text", "failed on %s", "alice_9f2a1c4e7b30__biology")
    assert "alice" not in line and "<redacted>" in line


def test_configure_disables_uvicorn_access_and_quietens_http_clients():
    app_logging.configure_logging("INFO", "text")
    assert logging.getLogger("uvicorn.access").disabled
    assert logging.getLogger("httpx").level == logging.WARNING
