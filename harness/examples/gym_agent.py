"""Gym Agent compatibility facade over ``harness.runtime.loop.PokemonRunner``."""
from __future__ import annotations

import time
from typing import Any

from dotenv import load_dotenv

from harness.actions.navigation import BIT_TRAINER_BATTLE
from harness.actions.pathfinding import astar, reachable_tiles, unexplored_edges
from harness.actions.raw import RawActionController, RawActionEnv
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_TOOLS,
    SYSTEM_PROMPT,
    TOOLS,
    TRUNCATION_RETRY_PROMPT,
    ToolRegistry,
    ToolRegistryEnv,
    parse_text_tool_call,
    system_prompt_for_config,
)
from harness.config import HarnessConfig
from harness.llm import (
    LLMClient,
    budget_usd_for_models,
    provider_from_env,
    resolve_agent_model,
)
from harness.memory.diagnostics import (
    CIRCUIT_BREAKER_IDLE_TURNS,
    CIRCUIT_BREAKER_PREFIX,
    ROUTE_LOOP_IDLE_TURNS,
    ROUTE_LOOP_PINGPONG_TRIPS,
    ROUTE_LOOP_PREFIX,
)
from harness.memory.working import DEFAULT_STEER_MAX_TURNS, MAX_NOTES_CHARS
from harness.memory.world import MAX_FAILED_GOTO_LINES, MAX_FAILED_GOTOS
from harness.meta import default_escalation_model
from harness.perception import (
    MAX_RECENT_EVENTS,
    format_bag_line as _format_bag_line,
    format_moves as _format_moves,
    story_progress_line as _story_progress_line,
    strip_image_urls as _strip_image_urls,
    target_identity as _target_identity,
)
from harness.runtime.autoplay import (
    AUTO_SAVE_HINT,
    BIT_ON_DUNGEON_WARP,
    BIT_STANDING_ON_DOOR,
    DEFAULT_INGAME_SAVE_INTERVAL_SEC,
    SAVE_MENU_HINT,
    START_MENU_MAX_DEX,
    START_MENU_MAX_NO_DEX,
    START_MENU_SAVE_DEX,
    START_MENU_SAVE_NO_DEX,
    START_MENU_TOP_X,
    START_MENU_TOP_Y,
    YES_NO_MAX_MENU_ITEM,
    YES_NO_TOP_X,
    YES_NO_TOP_Y,
)
from harness.runtime.loop import (
    MAX_HISTORY_TURNS,
    MAX_TOOL_CALLS_PER_TURN,
    PokemonRunner,
    _cached,
    _replay_assistant_content,
    replay_assistant_content,
)

load_dotenv()


def _gym_budget_usd() -> float:
    start = resolve_agent_model()
    return budget_usd_for_models(start, default_escalation_model(start))


def __getattr__(name: str) -> Any:
    if name == "BUDGET_USD":
        return _gym_budget_usd()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class GymAgent(PokemonRunner):
    name = "Gym Agent"

    def __init__(self, *, config: HarnessConfig | None = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)

    def _build_llm_client(self, config: HarnessConfig) -> Any:
        return LLMClient(
            provider_from_env(config=config),
            config=config,
            cancel_fn=self.should_stop,
        )


__all__ = [
    "AUTO_SAVE_HINT",
    "BIT_ON_DUNGEON_WARP",
    "BIT_STANDING_ON_DOOR",
    "BIT_TRAINER_BATTLE",
    "CIRCUIT_BREAKER_IDLE_TURNS",
    "CIRCUIT_BREAKER_PREFIX",
    "DEFAULT_INGAME_SAVE_INTERVAL_SEC",
    "DEFAULT_STEER_MAX_TURNS",
    "EVAL_SYSTEM_PROMPT",
    "EVAL_TOOLS",
    "GymAgent",
    "HarnessConfig",
    "LLMClient",
    "MAX_FAILED_GOTOS",
    "MAX_FAILED_GOTO_LINES",
    "MAX_HISTORY_TURNS",
    "MAX_NOTES_CHARS",
    "MAX_RECENT_EVENTS",
    "MAX_TOOL_CALLS_PER_TURN",
    "PokemonRunner",
    "ROUTE_LOOP_IDLE_TURNS",
    "ROUTE_LOOP_PINGPONG_TRIPS",
    "ROUTE_LOOP_PREFIX",
    "RawActionController",
    "RawActionEnv",
    "SAVE_MENU_HINT",
    "START_MENU_MAX_DEX",
    "START_MENU_MAX_NO_DEX",
    "START_MENU_SAVE_DEX",
    "START_MENU_SAVE_NO_DEX",
    "START_MENU_TOP_X",
    "START_MENU_TOP_Y",
    "SYSTEM_PROMPT",
    "TOOLS",
    "TRUNCATION_RETRY_PROMPT",
    "ToolRegistry",
    "ToolRegistryEnv",
    "YES_NO_MAX_MENU_ITEM",
    "YES_NO_TOP_X",
    "YES_NO_TOP_Y",
    "_cached",
    "_format_bag_line",
    "_format_moves",
    "_replay_assistant_content",
    "_story_progress_line",
    "_strip_image_urls",
    "_target_identity",
    "astar",
    "parse_text_tool_call",
    "provider_from_env",
    "reachable_tiles",
    "replay_assistant_content",
    "system_prompt_for_config",
    "time",
    "unexplored_edges",
]


if __name__ == "__main__":
    GymAgent().serve()
