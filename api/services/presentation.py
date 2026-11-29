from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit


_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_TRACEBACK = re.compile(r"(?m)^Traceback \(most recent call last\):[\s\S]*?(?=\n\S|\Z)")
_WINDOWS_PATH = re.compile(r"(?i)\b[a-z]:\\(?:[^\s<>:\"|?*]+\\?)+")
_POSIX_PATH = re.compile(r"(?<![:/\w])/(?:[\w.-]+/)+[\w.-]+")


def safe_report(value: object) -> str:
    if not isinstance(value, str):
        return ""
    report = _CODE_BLOCK.sub("", value)
    report = _TRACEBACK.sub("", report)
    report = _WINDOWS_PATH.sub("[path omitted]", report)
    report = _POSIX_PATH.sub("[path omitted]", report)
    return report.strip()


def source_domain(value: object) -> str:
    if not isinstance(value, str):
        return ""
    match = re.match(r"^https?://([^/:?#]+)", value, re.IGNORECASE)
    return match.group(1).lower() if match else ""


def safe_source_url(value: object) -> str:
    if not isinstance(value, str):
        return ""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return ""
    if parsed.username or parsed.password:
        return ""
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
