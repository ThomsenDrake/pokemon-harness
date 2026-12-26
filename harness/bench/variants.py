"""Named Gym Agent configurations for A/B trials.

The runner looks up a variant and builds the agent from that record. Later
variants plug in by registering another entry; they do not change the runner.
Variant A is the current harness, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


PromptBuilder = Callable[[], str]


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    prompt_builder: PromptBuilder | None = None
    extra_fields: dict[str, Any] = field(default_factory=dict)


def _current_system_prompt() -> str:
    from harness.examples.gym_agent import SYSTEM_PROMPT

    return SYSTEM_PROMPT


VARIANTS: dict[str, Variant] = {
    "A": Variant(
        name="A",
        description="Current Gym Agent harness, unchanged.",
        prompt_builder=None,
        extra_fields={},
    ),
}


def get_variant(name: str) -> Variant:
    try:
        return VARIANTS[name]
    except KeyError as exc:
        known = ", ".join(sorted(VARIANTS))
        raise SystemExit(f"unknown variant {name!r}; known: {known}") from exc


def variant_prompt(variant: Variant) -> str | None:
    """Return a replacement system prompt, or None to keep current behavior."""
    if variant.prompt_builder is None:
        return None
    return variant.prompt_builder()


# Imported by later variants that want the live prompt as a starting point.
CURRENT_PROMPT_BUILDER = _current_system_prompt
