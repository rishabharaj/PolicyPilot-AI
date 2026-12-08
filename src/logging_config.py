"""Logging configuration with mandatory PII redaction across all handlers."""

from __future__ import annotations

import logging
from typing import Any

from src.guardrails.pii import redact_pii


class PIIRedactingLogFilter(logging.Filter):
    """Logging filter that redacts PAN and Aadhaar PII from log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_pii(record.msg)
        else:
            record.msg = redact_pii(str(record.msg))

        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    key: self._sanitize_arg(val) for key, val in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(self._sanitize_arg(arg) for arg in record.args)
            else:
                record.args = self._sanitize_arg(record.args)
        return True

    @staticmethod
    def _sanitize_arg(value: Any) -> Any:
        if isinstance(value, str):
            return redact_pii(value)
        if isinstance(value, (list, tuple)):
            sanitized = [PIIRedactingLogFilter._sanitize_arg(v) for v in value]
            return tuple(sanitized) if isinstance(value, tuple) else sanitized
        if isinstance(value, dict):
            return {
                k: PIIRedactingLogFilter._sanitize_arg(v) for k, v in value.items()
            }
        return value


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root and policypilot loggers with PIIRedactingLogFilter."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    pii_filter = PIIRedactingLogFilter()

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    for handler in root_logger.handlers:
        if not any(isinstance(f, PIIRedactingLogFilter) for f in handler.filters):
            handler.addFilter(pii_filter)

    if not any(isinstance(f, PIIRedactingLogFilter) for f in root_logger.filters):
        root_logger.addFilter(pii_filter)

    app_logger = logging.getLogger("policypilot")
    app_logger.setLevel(numeric_level)
    if not any(isinstance(f, PIIRedactingLogFilter) for f in app_logger.filters):
        app_logger.addFilter(pii_filter)
    return app_logger
