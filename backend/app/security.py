"""Token validation helpers and access-log redaction (FR-SEC-01)."""

import hmac
import logging
import re

TOKEN_QUERY_PATTERN = re.compile(r"(?i)([?&]token=)[^&\s\"']+")
BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[^\s\"']+")


def is_token_valid(candidate: str | None, expected: str) -> bool:
    """Validate candidate token using constant-time comparison; empty expected disables auth."""
    if not expected:
        return True
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def extract_token(
    authorization: str | None,
    query_token: str | None,
    *,
    allow_query: bool = False,
) -> str | None:
    """Extract Bearer token from Authorization header, optionally falling back to ?token=."""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token
    if allow_query and query_token:
        cleaned = query_token.strip()
        if cleaned:
            return cleaned
    return None


def redact_secrets(text: str) -> str:
    """Replace token query parameters and Bearer header values with ***."""
    redacted = TOKEN_QUERY_PATTERN.sub(r"\1***", text)
    return BEARER_PATTERN.sub(r"\1***", redacted)


class RedactTokenLogFilter(logging.Filter):
    """Logging filter that strips ?token=... and Bearer ... values from Uvicorn logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize record message/args in place and always allow logging."""
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
            )
        elif isinstance(record.args, dict):
            record.args = {
                key: (redact_secrets(val) if isinstance(val, str) else val)
                for key, val in record.args.items()
            }
        return True


def install_log_redaction() -> None:
    """Attach RedactTokenLogFilter to Uvicorn loggers idempotently."""
    for logger_name in ("uvicorn.access", "uvicorn.error", "uvicorn"):
        target = logging.getLogger(logger_name)
        if not any(isinstance(flt, RedactTokenLogFilter) for flt in target.filters):
            target.addFilter(RedactTokenLogFilter())
