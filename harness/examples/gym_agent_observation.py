"""Backward-compatible re-export shim for observation helpers moved to harness.perception.observer."""
from __future__ import annotations

from typing import Any

from harness.perception.observer import (
    _BUTTON_RE,
    _NOTE_CALL_RE,
    _NOTE_KW_RE,
    _TEXT_TOOL_RE,
    _paren_args_at,
    _parse_note_text_args,
    format_bag_line as _format_bag_line,
    format_history_action_summary,
    format_moves as _format_moves,
    format_observation_brief,
    goto_history_outcome as _goto_history_outcome,
    parse_text_tool_call,
    story_progress_line as _story_progress_line,
    strip_image_urls as _strip_image_urls,
)


def _observation_brief(self: Any, status: dict[str, Any] | None = None) -> str:
    return format_observation_brief(self.state(), status)


def _history_action_summary(self: Any, actions: list[dict[str, Any]]) -> str:
    return format_history_action_summary(
        actions,
        goto_outcome_fn=lambda result: self._goto_history_outcome(result),
    )


__all__ = [
    "_BUTTON_RE",
    "_NOTE_CALL_RE",
    "_NOTE_KW_RE",
    "_TEXT_TOOL_RE",
    "_format_bag_line",
    "_format_moves",
    "_goto_history_outcome",
    "_history_action_summary",
    "_observation_brief",
    "_paren_args_at",
    "_parse_note_text_args",
    "_story_progress_line",
    "_strip_image_urls",
    "parse_text_tool_call",
]
