import json
import logging

from indic_rag.logging_utils import JsonFormatter, request_id_var, setup_logging


def test_json_formatter_includes_extra_and_request_id(capsys):
    setup_logging("INFO", json_logs=True)
    token = request_id_var.set("req-123")
    try:
        logging.getLogger("t").info("नमस्ते %s", "RBI", extra={"stage": "retrieve", "ms": 12})
    finally:
        request_id_var.reset(token)
    line = capsys.readouterr().err.strip().splitlines()[-1]
    rec = json.loads(line)
    assert rec["msg"] == "नमस्ते RBI"  # non-ASCII is kept readable
    assert rec["request_id"] == "req-123"
    assert rec["stage"] == "retrieve" and rec["ms"] == 12


def test_json_formatter_records_exceptions():
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.LogRecord("t", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    out = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in out["exc"]
