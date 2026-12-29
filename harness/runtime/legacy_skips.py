"""Quarantined legacy scene skips and Fire Red (.gba) Oak/Pallet macros.

QUARANTINED / FROZEN during the Gen 1 Red/Blue overhaul.
All helpers in this module are strictly gated on ``config.legacy_skips``:
- When ``config.legacy_skips`` is ``False`` (as in ``HarnessConfig.eval_preset()``),
  no skip fires and no emulator inputs or savestate loads are invoked.
- When ``config.legacy_skips`` is ``True`` (default in ``HarnessConfig.stream_preset()``),
  existing stream behavior is preserved unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from harness.config import HarnessConfig
from harness.meta import POST_BOULDER_KEYS

GEN1_OAKS_LAB_MAP_ID = 40
FRLG_PALLET_TOWN_MAP_ID = 768
FRLG_OAKS_LAB_MAP_ID = 1027

LAB_SOFTLOCK_FROZEN_TURNS = 6
LAB_SOFTLOCK_STATE_BY_MAP: dict[int, str] = {
    GEN1_OAKS_LAB_MAP_ID: "post-starter",
    FRLG_OAKS_LAB_MAP_ID: "post-starter-pokefirered",
}
LAB_SOFTLOCK_PAST_STARTER_MILESTONES = frozenset(
    {
        "viridian-city",
        "deliver-parcel",
        "route-2",
        "viridian-forest",
        "pewter-city",
        "ready-for-gym",
        "pewter-gym",
        "boulder-badge",
    }
)

FRLG_POST_STARTER_STATE = "post-starter-pokefirered"
FRLG_STEP_SETTLE_FRAMES = 24
FRLG_OAK_SCENE_TILE = (12, 1)
FRLG_OAK_SCENE_MAX_PRESSES = 40
FRLG_OAK_SCENE_WAIT_FRAMES = 240
FRLG_PALLET_DOOR_TILE = (6, 7)
FRLG_LAB_EXIT_TILE = (6, 12)
FRLG_LAB_DEPARTURE_A_PRESSES = 120
FRLG_LAB_DEPARTURE_WAIT_FRAMES = 240
FRLG_LAB_DEPARTURE_DOWN_STEPS = 6
FRLG_ROUTE1_APPROACH_TILE = (12, 1)
FRLG_ROUTE1_ENTRY_A_PRESSES = 20
FRLG_ROUTE1_ENTRY_WAIT_FRAMES = 160
FRLG_ROUTE1_ENTRY_UP_STEPS = 5


@dataclass(frozen=True)
class LegacySkipsEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    load_state: Callable[[str], Any]
    emit: Callable[[str, dict[str, Any]], Any]
    current_milestone_key: Callable[[], str | None]
    reached_milestones: Callable[[], Sequence[str]]
    goto_tile: Callable[[int, int], Any]
    single_step: Callable[[str, int], bool]
    clear_map_blockers: Callable[[int], None]


def _has_real_starter(status: dict[str, Any]) -> bool:
    return any((m.get("level") or 0) >= 1 for m in (status.get("party") or []))


class LegacySkips:
    """Quarantined lab softlock recovery and Fire Red Oak/Pallet scene skips."""

    def __init__(self, config: HarnessConfig, env: LegacySkipsEnv) -> None:
        self._config = config
        self._env = env
        self.frozen_xy: tuple[Any, Any, Any] | None = None
        self.frozen_turns: int = 0

    def run_turn_skips(self) -> bool:
        if not self._config.legacy_skips:
            return False
        if self.recover_lab_softlock():
            return True
        if self.step_off_frlg_pallet_door():
            return True
        if self.advance_frlg_oak_scene():
            return True
        if self.finish_frlg_lab_departure():
            return True
        if self.enter_frlg_route1_from_pallet():
            return True
        return False

    def recover_lab_softlock(self) -> bool:
        """Escape Oak's-lab rival-cutscene softlocks via clean post-starter states."""
        if not self._config.legacy_skips:
            return False
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        xy = (status.get("map_id"), pokemon.get("x"), pokemon.get("y"))
        if xy == self.frozen_xy:
            self.frozen_turns += 1
        else:
            self.frozen_xy = xy
            self.frozen_turns = 0
        if status.get("badges") or status.get("champion"):
            return False
        if any(
            key in LAB_SOFTLOCK_PAST_STARTER_MILESTONES or key in POST_BOULDER_KEYS
            for key in self._env.reached_milestones()
        ):
            return False
        map_id = status.get("map_id")
        state_name = LAB_SOFTLOCK_STATE_BY_MAP.get(map_id) if isinstance(map_id, int) else None
        if self.frozen_turns >= LAB_SOFTLOCK_FROZEN_TURNS and state_name and _has_real_starter(status):
            try:
                self._env.load_state(state_name)
                if isinstance(map_id, int):
                    self._env.clear_map_blockers(map_id)
                self.frozen_turns = 0
                self.frozen_xy = None
                self._env.emit("lifecycle", {"status": "lab_softlock_skip", "via": state_name})
                return True
            except Exception as exc:
                self._env.emit("warning", {"message": f"lab softlock skip failed: {exc}"})
        return False

    def advance_frlg_oak_scene(self) -> bool:
        """Deterministically trigger FRLG Oak's route-block scene from Pallet."""
        if not self._config.legacy_skips:
            return False
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        if (
            status.get("map_id") != FRLG_PALLET_TOWN_MAP_ID
            or (pokemon.get("x"), pokemon.get("y")) != FRLG_OAK_SCENE_TILE
        ):
            return False
        if _has_real_starter(status):
            return False

        for presses in range(1, FRLG_OAK_SCENE_MAX_PRESSES + 1):
            self._env.press("A")
            self._env.sequence([{"type": "wait", "frames": FRLG_OAK_SCENE_WAIT_FRAMES}])
            if self._env.status().get("map_id") == FRLG_OAKS_LAB_MAP_ID:
                try:
                    self._env.load_state(FRLG_POST_STARTER_STATE)
                    self._env.emit(
                        "lifecycle",
                        {
                            "status": "frlg_oak_scene_autoplay",
                            "presses": presses,
                            "via": FRLG_POST_STARTER_STATE,
                        },
                    )
                except Exception as exc:
                    self._env.emit("warning", {"message": f"FRLG post-starter skip failed: {exc}"})
                return True
        return False

    def step_off_frlg_pallet_door(self) -> bool:
        """Move off FRLG's exterior player-house warp before planning across Pallet."""
        if not self._config.legacy_skips:
            return False
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        if (
            status.get("map_id") != FRLG_PALLET_TOWN_MAP_ID
            or (pokemon.get("x"), pokemon.get("y")) != FRLG_PALLET_DOOR_TILE
        ):
            return False
        if _has_real_starter(status):
            return False
        self._env.press("RIGHT")
        self._env.sequence([{"type": "wait", "frames": FRLG_STEP_SETTLE_FRAMES}])
        self._env.emit("lifecycle", {"status": "frlg_step_off_pallet_door"})
        return True

    def finish_frlg_lab_departure(self) -> bool:
        """Clear FRLG's rival scene and leave Oak's lab after the starter."""
        if not self._config.legacy_skips:
            return False
        if self._env.current_milestone_key() != "route-1":
            return False
        status = self._env.status()
        if status.get("map_id") != FRLG_OAKS_LAB_MAP_ID:
            return False
        if not _has_real_starter(status):
            return False

        before_map = status.get("map_id")
        self._env.goto_tile(*FRLG_LAB_EXIT_TILE)
        status = self._env.status()
        if status.get("map_id") == before_map:
            for _ in range(FRLG_LAB_DEPARTURE_A_PRESSES):
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": FRLG_LAB_DEPARTURE_WAIT_FRAMES}])

            for _ in range(FRLG_LAB_DEPARTURE_DOWN_STEPS):
                if self._env.status().get("map_id") != before_map:
                    break
                if isinstance(before_map, int):
                    self._env.single_step("DOWN", before_map)

        after = self._env.status()
        if after.get("map_id") != before_map:
            if isinstance(before_map, int):
                self._env.clear_map_blockers(before_map)
            self._env.emit(
                "lifecycle",
                {
                    "status": "frlg_lab_departure",
                    "from": before_map,
                    "to": after.get("map_id"),
                },
            )
            return True
        return False

    def enter_frlg_route1_from_pallet(self) -> bool:
        """Handle FRLG Pallet's scripted north edge after the starter."""
        if not self._config.legacy_skips:
            return False
        if self._env.current_milestone_key() != "route-1":
            return False
        status = self._env.status()
        if status.get("map_id") != FRLG_PALLET_TOWN_MAP_ID:
            return False
        if not _has_real_starter(status):
            return False

        before_map = status.get("map_id")
        self._env.goto_tile(*FRLG_ROUTE1_APPROACH_TILE)
        if self._env.status().get("map_id") == before_map:
            for _ in range(FRLG_ROUTE1_ENTRY_A_PRESSES):
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": FRLG_ROUTE1_ENTRY_WAIT_FRAMES}])
            for _ in range(FRLG_ROUTE1_ENTRY_UP_STEPS):
                if self._env.status().get("map_id") != before_map:
                    break
                if isinstance(before_map, int):
                    self._env.single_step("UP", before_map)

        after = self._env.status()
        if after.get("map_id") != before_map:
            if isinstance(before_map, int):
                self._env.clear_map_blockers(before_map)
            self._env.emit(
                "lifecycle",
                {
                    "status": "frlg_route1_entry",
                    "from": before_map,
                    "to": after.get("map_id"),
                },
            )
            return True
        return False
