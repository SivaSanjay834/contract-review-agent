"""
Application logging with secret masking (BRD 7: API keys must not appear in logs).

* `configure_logging()` is idempotent - call it at app/script start-up.
* `SecretMaskingFilter` redacts the configured API key value and common key/token
  patterns from every log record, including formatted args and exception text.
"""

from __future__ import annotations

import logging
import re
import sys

from app.config import get_settings

REDACTED = "***REDACTED***"

_SECRET_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),                         # Groq keys
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),        # OpenAI / Anthropic style keys
    re.compile(r"hf_[A-Za-z0-9]{20,}"),                          # Hugging Face tokens
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}"),          # Authorization: Bearer ...
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[=:]\s*)['\"]?[^\s'\",;]{6,}"),
]

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def mask_secrets(text: str) -> str:
    """Return `text` with any known secret value or secret-looking token redacted."""
    if not text:
        return text
    settings = get_settings()
    if settings.groq_api_key:
        raw = settings.groq_api_key.get_secret_value()
        if raw and len(raw) >= 6:
            text = text.replace(raw, REDACTED)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


class SecretMaskingFilter(logging.Filter):
    """Redacts secrets from the final message and from exception tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = mask_secrets(message)
        record.args = ()
        if record.exc_info:
            formatted = logging.Formatter().formatException(record.exc_info)
            record.exc_text = mask_secrets(formatted)
            record.exc_info = None
        return True


def configure_logging(level: str | None = None) -> None:
    """Configure the root logger once with masking on every handler."""
    global _configured
    level_name = (level or get_settings().log_level or "INFO").upper()

    root = logging.getLogger()
    root.setLevel(level_name)
    if _configured:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    handler.addFilter(SecretMaskingFilter())

    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)

    # Quieten noisy third-party loggers.
    for noisy in ("chromadb", "httpx", "httpcore", "urllib3", "sentence_transformers", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
