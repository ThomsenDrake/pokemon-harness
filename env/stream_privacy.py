"""Sanitize overlay/status text before it can reach the livestream HUD.

The writer allowlists status.json fields. The overlay parser runs the same
sanitizer so a hand-edited or stale file still cannot render paths, hosts,
URLs, keys, or error dumps.
"""
from __future__ import annotations

import re
import socket
from typing import Any

THINKING_TEXT = "chonk is thinking..."
REBOOT_TEXT = "chonk is rebooting"
REDACTED = "[redacted]"

STATUS_FIELDS = (
    "location",
    "map_id",
    "badges",
    "party_hp",
    "action",
    "reasoning",
    "goal",
    "model",
)
PARTY_FIELDS = ("name", "hp", "max_hp", "level")

_ERROR_MARKERS = (
    "traceback (most recent call last)",
    "traceback:",
    'file "',
    "file '",
    "exception:",
    "error:",
    "api error",
    "api_error",
    "status_code",
    "status code",
    "raw api",
    "openai.",
    "httpx.",
    "mistral_api_key",
    "x_stream_key",
    "x_rtmp_url",
    "authorization:",
    "bearer ",
    "internal server error",
    '{"error"',
    "{'error'",
)

_URL_RE = re.compile(r"\b(?:https?|rtmps?|file|wss?)://[^\s]+", re.IGNORECASE)
_PATH_RE = re.compile(
    r"(?:(?:/home|/Users|/run|/etc|/var|/tmp|/opt|/usr|/root|/proc|/dev)/[^\s]+|"
    r"~/?[^\s]*|"
    r"[A-Za-z]:\\[^\s]+|"
    r"\./[^\s]+|"
    r"\.\./[^\s]+)"
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
_IPV6_RE = re.compile(r"\b(?:[0-9a-f]{1,4}:){2,7}[0-9a-f]{1,4}\b", re.IGNORECASE)
_TAILNET_RE = re.compile(r"\b[a-z0-9.-]+\.ts\.net\b", re.IGNORECASE)
_LOCALHOST_RE = re.compile(r"\b(?:localhost|127\.0\.0\.1|::1)\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}=([^\s]+)")
_KEYISH_RE = re.compile(
    r"\b(?:sk-|rk-|ghp_|github_pat_|xox[baprs]-)[A-Za-z0-9_\-]{8,}\b"
)
_LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_\-]{32,}\b")
_HOME_USER_RE = re.compile(r"(?:/home/|/Users/)([^/\s]+)")


def looks_like_error_text(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ERROR_MARKERS)


def sanitize_overlay_text(text: str, *, error_fallback: str | None = None) -> str:
    """Redact private tokens. Error dumps become ``error_fallback`` when set."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    if error_fallback is not None and looks_like_error_text(cleaned):
        return error_fallback
    cleaned = _URL_RE.sub(REDACTED, cleaned)
    cleaned = _PATH_RE.sub(REDACTED, cleaned)
    cleaned = _HOME_USER_RE.sub(REDACTED, cleaned)
    cleaned = _IPV4_RE.sub(REDACTED, cleaned)
    cleaned = _IPV6_RE.sub(REDACTED, cleaned)
    cleaned = _TAILNET_RE.sub(REDACTED, cleaned)
    cleaned = _LOCALHOST_RE.sub(REDACTED, cleaned)
    cleaned = _EMAIL_RE.sub(REDACTED, cleaned)
    cleaned = _ENV_ASSIGN_RE.sub(REDACTED, cleaned)
    cleaned = _KEYISH_RE.sub(REDACTED, cleaned)
    cleaned = _LONG_TOKEN_RE.sub(REDACTED, cleaned)
    hostname = _local_hostname()
    if hostname and hostname.lower() not in {"localhost"} and len(hostname) >= 3:
        cleaned = re.sub(re.escape(hostname), REDACTED, cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split())
    if error_fallback is not None and (not cleaned or cleaned == REDACTED):
        return error_fallback
    return cleaned


def sanitize_status_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Return an allowlisted, sanitized status object."""
    source = payload if isinstance(payload, dict) else {}
    party_in = source.get("party_hp")
    party: list[dict[str, Any]] = []
    if isinstance(party_in, (list, tuple)):
        for item in party_in[:6]:
            if not isinstance(item, dict):
                continue
            mon = {key: item.get(key) for key in PARTY_FIELDS if key in item}
            name = sanitize_overlay_text(_as_text(mon.get("name"))) or "???"
            entry: dict[str, Any] = {
                "name": name,
                "hp": mon.get("hp"),
                "max_hp": mon.get("max_hp"),
            }
            if "level" in mon:
                entry["level"] = mon.get("level")
            party.append(entry)
    badges_in = source.get("badges")
    badges: list[str] = []
    if isinstance(badges_in, str) and badges_in.strip():
        badges = [sanitize_overlay_text(badges_in)]
    elif isinstance(badges_in, (list, tuple)):
        for item in badges_in:
            text = sanitize_overlay_text(_as_text(item))
            if text:
                badges.append(text)
    location = sanitize_overlay_text(_as_text(source.get("location")))
    goal = sanitize_overlay_text(_as_text(source.get("goal")))
    action = sanitize_overlay_text(_as_text(source.get("action")), error_fallback=THINKING_TEXT)
    reasoning = sanitize_overlay_text(
        _as_text(source.get("reasoning")),
        error_fallback=THINKING_TEXT,
    )
    model = sanitize_overlay_text(_as_text(source.get("model")))
    out: dict[str, Any] = {
        "location": location,
        "badges": badges,
        "party_hp": party,
        "action": action,
        "reasoning": reasoning,
    }
    if goal:
        out["goal"] = goal
    if "map_id" in source:
        out["map_id"] = source.get("map_id")
    if model:
        out["model"] = model
    return out


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return ""


def _local_hostname() -> str:
    try:
        return socket.gethostname().strip()
    except OSError:
        return ""
