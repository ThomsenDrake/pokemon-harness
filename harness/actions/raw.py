"""Raw button press, wait, and starter-pickup action controller."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.sprites_gen1 import adjacent_direction
from env.text_gen1 import (
    classify_control,
    shop_menu_open,
    start_menu_open,
    text_box_open,
)
from harness.actions.battle import (
    active_battle_mon_loaded,
    battle_action_menu_open,
    battle_message_box_up,
    battle_move_menu_open,
    safari_battle_menu_open,
    two_option_menu_ready,
)
from harness.actions.navigation import script_holds_movement
from harness.actions.pathfinding import solid_goto_tile
from harness.memory.world import DELTA
from harness.perception.observer import resolve_in_front

VALID_BUTTONS: frozenset[str] = frozenset(
    {"A", "B", "UP", "DOWN", "LEFT", "RIGHT", "START", "SELECT"}
)
MAX_PRESS_BUTTONS = 6
MAX_DIALOGUE_SEEN_BOXES = 8
MAX_DIALOGUE_SEEN_CHARS = 1000
PRESS_SETTLE_FRAMES = 30
INTERACT_SETTLE_STEP_FRAMES = 10
INTERACT_SETTLE_MAX_POLLS = 15
EMPTY_TRANSITION_STEP_FRAMES = 20
EMPTY_TRANSITION_MAX_POLLS = 30
SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES = 20
SCRIPTED_DIALOGUE_DRAIN_MAX_POLLS = 25
SPRITES_UPDATE_SUSPENDED = 0xFF
HEALING_MACHINE_OAM_HIDDEN_Y = 0xA0
HEALING_MACHINE_MONITOR_TILE = 0x7C
POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES = 10
POST_DIALOGUE_CLOSE_SETTLE_POLLS = 2
DEFAULT_WAIT_FRAMES = 30
MAX_WAIT_FRAMES = 600
FRLG_OAKS_LAB_MAP_ID = 1027
STARTER_ATTEMPTS_GEN1 = 16
STARTER_ATTEMPTS_FRLG = 40
STARTER_WAIT_FRAMES_GEN1 = 50
STARTER_WAIT_FRAMES_FRLG = 300
STARTER_TRAILING_A_PRESSES = 2


def raw_party_count(state: Mapping[str, Any] | None) -> int:
    pokemon = (state or {}).get("pokemon")
    if not isinstance(pokemon, Mapping):
        return 0
    value = pokemon.get("party_count")
    return value if isinstance(value, int) else 0


def normalize_press_buttons(
    buttons: Any,
    *,
    max_buttons: int = MAX_PRESS_BUTTONS,
) -> list[str]:
    if not isinstance(buttons, (list, tuple)):
        return []
    return [str(button) for button in buttons[:max_buttons]]


def clamp_wait_frames(frames: Any, *, default: int = DEFAULT_WAIT_FRAMES) -> int:
    if isinstance(frames, bool) or not isinstance(frames, int):
        try:
            frames = int(frames)
        except (TypeError, ValueError):
            return default
    if frames < 1:
        return 1
    if frames > MAX_WAIT_FRAMES:
        return MAX_WAIT_FRAMES
    return frames


def interaction_target_for_press(
    status_before: Mapping[str, Any],
    x: int,
    y: int,
    facing: str,
) -> Any:
    dx, dy = DELTA[facing]
    return next(
        (
            obj["slot"]
            for obj in status_before.get("objects") or []
            if isinstance(obj, Mapping)
            and "slot" in obj
            and (obj.get("x"), obj.get("y")) == (x + dx, y + dy)
        ),
        (x + dx, y + dy),
    )


def _extract_control_and_text(
    st_dict: Mapping[str, Any], pk_dict: Mapping[str, Any]
) -> tuple[str | None, str]:
    ctrl = st_dict.get("control")
    if not isinstance(ctrl, str) or not ctrl:
        ctrl = classify_control(dict(pk_dict), dict(st_dict))
    raw_text = st_dict.get("screen_text")
    text = raw_text if isinstance(raw_text, str) else ""
    return ctrl, text


def _normalize_dialogue_box(text: Any) -> str:
    if not isinstance(text, str) or not text:
        return ""
    parts = [
        " ".join(line.split())
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    joined = " / ".join(part for part in parts if part)
    while joined.endswith("▼"):
        joined = joined[:-1].rstrip()
        if joined.endswith("/"):
            joined = joined[:-1].rstrip()
    return joined


def _dialogue_cmp_key(normalized: str) -> str:
    if not normalized:
        return ""
    return " ".join(normalized.replace("/", " ").split())


def _record_dialogue_box(
    recorded: list[str],
    state: Mapping[str, Any],
    st_dict: Mapping[str, Any],
    pk_dict: Mapping[str, Any],
    pre_call_cmp: str,
) -> None:
    ctrl, raw_text = _extract_control_and_text(st_dict, pk_dict)
    if not raw_text.strip():
        return
    if ctrl == "MENU" or st_dict.get("menu") is not None:
        return
    if _has_active_menu_cursor(state, st_dict, pk_dict, raw_text):
        return
    cand = _normalize_dialogue_box(raw_text)
    if not cand:
        return
    cand_cmp = _dialogue_cmp_key(cand)
    if not cand_cmp:
        return
    if not recorded and pre_call_cmp and cand_cmp == pre_call_cmp:
        return
    if recorded:
        prev_cmp = _dialogue_cmp_key(recorded[-1])
        if cand_cmp == prev_cmp or prev_cmp.startswith(cand_cmp):
            return
        if cand_cmp.startswith(prev_cmp):
            recorded[-1] = cand
            return
    recorded.append(cand)


def _finalize_dialogue_seen(
    recorded: list[str],
    final_text: Any,
    *,
    max_boxes: int = MAX_DIALOGUE_SEEN_BOXES,
    max_chars: int = MAX_DIALOGUE_SEEN_CHARS,
) -> list[str]:
    if not recorded:
        return []
    items = list(recorded)
    final_cmp = _dialogue_cmp_key(_normalize_dialogue_box(final_text))
    while items and final_cmp:
        last_cmp = _dialogue_cmp_key(items[-1])
        if last_cmp == final_cmp or final_cmp.startswith(last_cmp):
            items.pop()
        else:
            break
    if not items:
        return []
    bounded: list[str] = []
    total = 0
    for box in items[:max_boxes]:
        if total + len(box) <= max_chars:
            bounded.append(box)
            total += len(box)
        else:
            remaining = max_chars - total
            if remaining >= 20:
                bounded.append(box[: remaining - 3].rstrip() + "...")
            break
    return bounded


def _extract_frame(
    state: Mapping[str, Any], status: Mapping[str, Any]
) -> int | None:
    raw = state.get("frame")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    raw_status = status.get("frame")
    if isinstance(raw_status, int) and not isinstance(raw_status, bool):
        return raw_status
    return None


def _is_in_battle_state(
    st_dict: Mapping[str, Any], pk_dict: Mapping[str, Any]
) -> bool:
    ctrl, _text = _extract_control_and_text(st_dict, pk_dict)
    return bool(st_dict.get("battle")) or bool(pk_dict.get("in_battle")) or ctrl == "BATTLE"


def _is_plain_dialogue(
    st_dict: Mapping[str, Any], pk_dict: Mapping[str, Any]
) -> bool:
    ctrl, _text = _extract_control_and_text(st_dict, pk_dict)
    in_battle = _is_in_battle_state(st_dict, pk_dict)
    return ctrl == "DIALOGUE" and st_dict.get("menu") is None and not in_battle


def _is_free_overworld(
    st_dict: Mapping[str, Any], pk_dict: Mapping[str, Any]
) -> bool:
    ctrl, text = _extract_control_and_text(st_dict, pk_dict)
    in_battle = _is_in_battle_state(st_dict, pk_dict)
    return (
        ctrl in {"OVERWORLD", "FREE"}
        and not in_battle
        and st_dict.get("menu") is None
        and not text.strip()
        and not text_box_open(dict(pk_dict))
        and not script_holds_movement(pk_dict)
    )


def _has_active_menu_cursor(
    state: Mapping[str, Any],
    st_dict: Mapping[str, Any],
    pk_dict: Mapping[str, Any],
    text: str,
) -> bool:
    if st_dict.get("menu") is not None:
        return True
    ctrl, _ = _extract_control_and_text(st_dict, pk_dict)
    has_text = bool(text.strip())
    if ctrl == "MENU":
        if has_text or start_menu_open(dict(pk_dict)) or shop_menu_open(dict(pk_dict)):
            return True
        return not two_option_menu_ready(pk_dict)
    if has_text and two_option_menu_ready(pk_dict):
        return True
    in_battle = _is_in_battle_state(st_dict, pk_dict)
    if in_battle and not battle_message_box_up(pk_dict):
        effective_state: Mapping[str, Any] = (
            state
            if state.get("status") is st_dict
            else {"status": st_dict, "pokemon": pk_dict}
        )
        wram_battle_menu = safari_battle_menu_open(pk_dict) or (
            active_battle_mon_loaded(effective_state)
            and (
                battle_action_menu_open(pk_dict)
                or battle_move_menu_open(pk_dict)
            )
        )
        if wram_battle_menu:
            if not has_text:
                return True
            if "▶" in text or "▷" in text:
                return True
    return False


def _is_text_advance_context(
    state: Mapping[str, Any],
    st_dict: Mapping[str, Any],
    pk_dict: Mapping[str, Any],
) -> bool:
    ctrl, text = _extract_control_and_text(st_dict, pk_dict)
    if _has_active_menu_cursor(state, st_dict, pk_dict, text):
        return False
    return ctrl in {"DIALOGUE", "BATTLE"} or bool(text.strip())


def _is_empty_transition(
    state: Mapping[str, Any], st_dict: Mapping[str, Any]
) -> bool:
    pokemon_raw = state.get("pokemon")
    pk_dict = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
    ctrl, text = _extract_control_and_text(st_dict, pk_dict)
    if text.strip():
        return False
    if _has_active_menu_cursor(state, st_dict, pk_dict, text):
        return False
    if ctrl in {"DIALOGUE", "BATTLE"}:
        return True
    if text_box_open(pk_dict) or script_holds_movement(pk_dict):
        return True
    return False


def _drain_empty_transition_tracked_fn(
    state_fn: Callable[[], dict[str, Any]],
    status_fn: Callable[[], dict[str, Any]],
    sequence_fn: Callable[[list[dict[str, Any]]], Any],
    should_stop_fn: Callable[[], bool],
    state: dict[str, Any],
    status: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    if should_stop_fn() or not _is_empty_transition(state, status):
        return state, status, False

    prev_frame = _extract_frame(state, status)
    no_frame_polls = 0
    exhausted = True
    for _ in range(EMPTY_TRANSITION_MAX_POLLS):
        if should_stop_fn():
            exhausted = False
            break
        sequence_fn([{"type": "wait", "frames": EMPTY_TRANSITION_STEP_FRAMES}])
        state = state_fn()
        status_raw = state.get("status")
        status = (
            dict(status_raw)
            if isinstance(status_raw, Mapping)
            else status_fn()
        )
        if not _is_empty_transition(state, status):
            exhausted = False
            break
        cur_frame = _extract_frame(state, status)
        if cur_frame is not None:
            if prev_frame is not None and cur_frame == prev_frame:
                break
            prev_frame = cur_frame
            no_frame_polls = 0
        else:
            no_frame_polls += 1
            if no_frame_polls >= 2:
                break
    return state, status, exhausted


def _settle_dialogue_text_fn(
    state_fn: Callable[[], dict[str, Any]],
    status_fn: Callable[[], dict[str, Any]],
    sequence_fn: Callable[[list[dict[str, Any]]], Any],
    should_stop_fn: Callable[[], bool],
    state: dict[str, Any],
    status: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    def _is_text_settle_active(
        st_full: Mapping[str, Any],
        st_dict: Mapping[str, Any],
        pk_dict: Mapping[str, Any],
        ctrl: str | None,
        text: str,
    ) -> bool:
        if not text.strip() or "▼" in text:
            return False
        if _has_active_menu_cursor(st_full, st_dict, pk_dict, text):
            return False
        if ctrl in {"OVERWORLD", "FREE", "MENU"}:
            return False
        return ctrl in {"DIALOGUE", "BATTLE"} or bool(text.strip())

    pokemon_raw = state.get("pokemon")
    pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
    ctrl, last_text = _extract_control_and_text(status, pk)
    if should_stop_fn() or not _is_text_settle_active(
        state, status, pk, ctrl, last_text
    ):
        return state, status

    prev_frame = _extract_frame(state, status)
    stable = 0
    for _ in range(INTERACT_SETTLE_MAX_POLLS):
        if should_stop_fn():
            break
        sequence_fn([{"type": "wait", "frames": INTERACT_SETTLE_STEP_FRAMES}])
        state = state_fn()
        status_raw = state.get("status")
        status = (
            dict(status_raw)
            if isinstance(status_raw, Mapping)
            else status_fn()
        )
        pokemon_raw = state.get("pokemon")
        pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        ctrl, cur_text = _extract_control_and_text(status, pk)
        if not _is_text_settle_active(state, status, pk, ctrl, cur_text):
            break
        cur_frame = _extract_frame(state, status)
        if prev_frame is not None and cur_frame is not None and cur_frame == prev_frame:
            break
        prev_frame = cur_frame
        if cur_text == last_text:
            stable += 1
            if stable >= 2:
                break
        else:
            stable = 0
            last_text = cur_text
    return state, status


def _is_healing_machine_active(pk_dict: Mapping[str, Any]) -> bool:
    sprites_enabled = pk_dict.get("sprites_enabled")
    if (
        not isinstance(sprites_enabled, int)
        or sprites_enabled != SPRITES_UPDATE_SUSPENDED
    ):
        return False
    oam_y = pk_dict.get("heal_oam_y")
    oam_tile = pk_dict.get("heal_oam_tile")
    return (
        isinstance(oam_y, int)
        and 0 < oam_y < HEALING_MACHINE_OAM_HIDDEN_Y
        and isinstance(oam_tile, int)
        and oam_tile == HEALING_MACHINE_MONITOR_TILE
    )


def _is_scripted_dialogue_animation(
    state: Mapping[str, Any],
    st_dict: Mapping[str, Any],
    pk_dict: Mapping[str, Any],
) -> bool:
    ctrl, text = _extract_control_and_text(st_dict, pk_dict)
    if not text.strip() or "▼" in text:
        return False
    if _is_in_battle_state(st_dict, pk_dict):
        return False
    if _has_active_menu_cursor(state, st_dict, pk_dict, text):
        return False
    if ctrl != "DIALOGUE":
        return False
    return script_holds_movement(pk_dict) or _is_healing_machine_active(pk_dict)


def _drain_scripted_dialogue_fn(
    state_fn: Callable[[], dict[str, Any]],
    status_fn: Callable[[], dict[str, Any]],
    sequence_fn: Callable[[list[dict[str, Any]]], Any],
    should_stop_fn: Callable[[], bool],
    state: dict[str, Any],
    status: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    pokemon_raw = state.get("pokemon")
    pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
    if should_stop_fn() or not _is_scripted_dialogue_animation(state, status, pk):
        return state, status

    _ctrl, raw_initial = _extract_control_and_text(status, pk)
    initial_text = raw_initial.strip()
    prev_frame = _extract_frame(state, status)
    no_frame_polls = 0
    unlocked_grace = False
    for _ in range(SCRIPTED_DIALOGUE_DRAIN_MAX_POLLS):
        if should_stop_fn():
            break
        sequence_fn([{"type": "wait", "frames": SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES}])
        state = state_fn()
        status_raw = state.get("status")
        status = (
            dict(status_raw)
            if isinstance(status_raw, Mapping)
            else status_fn()
        )
        pokemon_raw = state.get("pokemon")
        pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        ctrl, cur_text = _extract_control_and_text(status, pk)
        if "▼" in cur_text:
            break
        if _is_in_battle_state(status, pk):
            break
        if _has_active_menu_cursor(state, status, pk, cur_text):
            break
        if ctrl != "DIALOGUE":
            break
        if cur_text.strip() != initial_text:
            break
        if not _is_scripted_dialogue_animation(state, status, pk):
            if unlocked_grace:
                break
            unlocked_grace = True
        else:
            unlocked_grace = False
        cur_frame = _extract_frame(state, status)
        if cur_frame is not None:
            if prev_frame is not None and cur_frame == prev_frame:
                break
            prev_frame = cur_frame
            no_frame_polls = 0
        else:
            no_frame_polls += 1
            if no_frame_polls >= 2:
                break

    if _is_empty_transition(state, status):
        state, status, _exhausted = _drain_empty_transition_tracked_fn(
            state_fn, status_fn, sequence_fn, should_stop_fn, state, status
        )
    state, status = _settle_dialogue_text_fn(
        state_fn, status_fn, sequence_fn, should_stop_fn, state, status
    )
    return state, status


def drain_and_settle_wait_only(
    state_fn: Callable[[], dict[str, Any]],
    status_fn: Callable[[], dict[str, Any]],
    sequence_fn: Callable[[list[dict[str, Any]]], Any],
    should_stop_fn: Callable[[], bool],
    state: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if state is None:
        state = state_fn()
    if status is None:
        status_raw = state.get("status")
        status = (
            dict(status_raw)
            if isinstance(status_raw, Mapping)
            else status_fn()
        )
    state, status, exhausted = _drain_empty_transition_tracked_fn(
        state_fn, status_fn, sequence_fn, should_stop_fn, state, status
    )
    state, status = _settle_dialogue_text_fn(
        state_fn, status_fn, sequence_fn, should_stop_fn, state, status
    )
    if not exhausted and _is_empty_transition(state, status):
        state, status, _exhausted2 = _drain_empty_transition_tracked_fn(
            state_fn, status_fn, sequence_fn, should_stop_fn, state, status
        )
        state, status = _settle_dialogue_text_fn(
            state_fn, status_fn, sequence_fn, should_stop_fn, state, status
        )
    state, status = _drain_scripted_dialogue_fn(
        state_fn, status_fn, sequence_fn, should_stop_fn, state, status
    )
    return state, status


@dataclass(frozen=True)
class RawActionEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    snapshot_status: Callable[[], dict[str, Any]]
    position: Callable[[dict[str, Any]], tuple[int | None, int | None]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    facing_direction: Callable[[], str | None]
    overworld_movement_attempt: Callable[[], bool]
    text_box_holds_control: Callable[[], bool]
    forget_wall: Callable[[Any, Any, Any, str], None]
    record_wall: Callable[[Any, Any, Any, str, dict[str, Any] | None], None]
    record_taken_warp: Callable[[dict[str, Any], tuple[Any, Any], str | None], None]
    record_tile_visit: Callable[[dict[str, Any] | None], None]
    perception_snapshot: Callable[[], dict[str, Any]]
    update_interaction: Callable[[str, dict[str, Any], dict[str, Any], dict[str, Any]], None]
    on_guidance_interaction: Callable[[tuple[Any, Any]], None]
    party_count: Callable[[], int] | None = None
    tool_goto: Callable[[int, int], dict[str, Any]] | None = None
    tool_goto_adjacent: Callable[[int, int], dict[str, Any]] | None = None
    should_stop: Callable[[], bool] = lambda: False
    eval_mode: Callable[[], bool] = lambda: False


class RawActionController:
    def __init__(self, env: RawActionEnv) -> None:
        self._env = env

    def party_count(self) -> int:
        if self._env.party_count is not None:
            return self._env.party_count()
        return raw_party_count(self._env.state())

    def tool_press(self, buttons: list[str]) -> dict[str, Any]:
        return self._press_buttons(buttons, settle=self._env.eval_mode())

    def _press_buttons(
        self, buttons: list[str], *, settle: bool
    ) -> dict[str, Any]:
        eval_mode = self._env.eval_mode()
        if eval_mode:
            start_state = self._env.state()
            start_status_raw = start_state.get("status")
            start_status = (
                dict(start_status_raw)
                if isinstance(start_status_raw, Mapping)
                else self._env.status()
            )
            start_map = start_status.get("map_id")
            start_pk_raw = start_state.get("pokemon")
            start_pk = (
                dict(start_pk_raw) if isinstance(start_pk_raw, Mapping) else {}
            )
            started_in_dialogue = _is_plain_dialogue(start_status, start_pk)
            started_in_overworld = _is_free_overworld(start_status, start_pk)
        else:
            start_status = self._env.status()
            start_map = start_status.get("map_id")
            started_in_dialogue = False
            started_in_overworld = False
        capped = buttons[:MAX_PRESS_BUTTONS]
        capture_dialogue = eval_mode and settle and len(capped) > 1
        pre_call_cmp = (
            _dialogue_cmp_key(_normalize_dialogue_box(start_status.get("screen_text")))
            if capture_dialogue
            else ""
        )
        dialogue_recorded: list[str] = []
        pressed: list[str] = []
        stopped_reason: str | None = None
        dialogue_closed_in_batch = False
        last_settled = False
        last_button_started_in_dialogue = False
        last_button_started_in_battle = False
        for idx, button in enumerate(capped):
            button_started_in_dialogue = False
            button_started_in_battle = False
            button_is_text_advance = False
            if eval_mode:
                cur_state = self._env.state()
                cur_st_raw = cur_state.get("status")
                cur_st = (
                    dict(cur_st_raw)
                    if isinstance(cur_st_raw, Mapping)
                    else self._env.status()
                )
                cur_pk_raw = cur_state.get("pokemon")
                cur_pk = dict(cur_pk_raw) if isinstance(cur_pk_raw, Mapping) else {}
                if capture_dialogue and idx > 0:
                    _record_dialogue_box(
                        dialogue_recorded, cur_state, cur_st, cur_pk, pre_call_cmp
                    )
                if dialogue_closed_in_batch:
                    if _is_free_overworld(cur_st, cur_pk):
                        if button == "A":
                            stopped_reason = "dialogue_closed"
                            break
                        if button != "B":
                            dialogue_closed_in_batch = False
                    else:
                        dialogue_closed_in_batch = False
                button_started_in_dialogue = _is_plain_dialogue(cur_st, cur_pk)
                button_started_in_battle = _is_in_battle_state(cur_st, cur_pk)
                button_is_text_advance = (
                    button in {"A", "B"}
                    and _is_text_advance_context(cur_state, cur_st, cur_pk)
                )
            last_button_started_in_dialogue = button_started_in_dialogue
            last_button_started_in_battle = button_started_in_battle
            before_snap = None
            try:
                before_snap = self._env.perception_snapshot()
            except Exception:
                before_snap = None
            try:
                status_before = self._env.snapshot_status()
                before_map = status_before.get("map_id")
                before_xy = self._env.position(status_before)
                facing_before = self._env.facing_direction()
                learn_wall = button in DELTA and self._env.overworld_movement_attempt()
                talking = button == "A" and self._env.overworld_movement_attempt()
                self._env.press(button)
                pressed.append(button)
                self._env.sequence([{"type": "wait", "frames": PRESS_SETTLE_FRAMES}])
                after_status = self._env.status()
                after_map = after_status.get("map_id")
                x, y = before_xy
                if (
                    talking
                    and before_map == after_map
                    and facing_before in DELTA
                    and x is not None
                    and y is not None
                    and self._env.text_box_holds_control()
                ):
                    target = interaction_target_for_press(status_before, x, y, facing_before)
                    self._env.on_guidance_interaction((before_map, target))
                direction = button if button in DELTA else None
                if after_map != before_map:
                    if learn_wall:
                        self._env.forget_wall(before_map, before_xy[0], before_xy[1], button)
                    self._env.record_taken_warp(status_before, before_xy, direction)
                else:
                    self._env.record_taken_warp(status_before, before_xy, direction)
                    if self._env.status().get("map_id") != before_map:
                        if learn_wall:
                            self._env.forget_wall(before_map, before_xy[0], before_xy[1], button)
                    elif learn_wall:
                        after_xy = self._env.position(after_status)
                        if after_xy != before_xy:
                            self._env.forget_wall(before_map, before_xy[0], before_xy[1], button)
                        elif facing_before == button:
                            self._env.record_wall(
                                before_map,
                                before_xy[0],
                                before_xy[1],
                                button,
                                status_before,
                            )
            finally:
                self._env.record_tile_visit(None)
                if before_snap is not None:
                    try:
                        self._env.update_interaction(
                            "press",
                            {"buttons": [button]},
                            before_snap,
                            self._env.perception_snapshot(),
                        )
                    except Exception:
                        pass
            last_settled = False
            if idx + 1 < len(capped):
                should_settle_step = False
                check_state: dict[str, Any] | None = None
                check_st: dict[str, Any] | None = None
                if settle and button_is_text_advance:
                    should_settle_step = True
                elif settle and button in {"A", "B"}:
                    check_state = self._env.state()
                    check_st_raw = check_state.get("status")
                    check_st = (
                        dict(check_st_raw)
                        if isinstance(check_st_raw, Mapping)
                        else self._env.status()
                    )
                    check_pk_raw = check_state.get("pokemon")
                    check_pk = (
                        dict(check_pk_raw)
                        if isinstance(check_pk_raw, Mapping)
                        else {}
                    )
                    if _is_empty_transition(
                        check_state, check_st
                    ) or _is_text_advance_context(check_state, check_st, check_pk):
                        should_settle_step = True
                if should_settle_step:
                    if check_state is None or check_st is None:
                        check_state = self._env.state()
                        check_st_raw = check_state.get("status")
                        check_st = (
                            dict(check_st_raw)
                            if isinstance(check_st_raw, Mapping)
                            else self._env.status()
                        )
                    check_state, check_st = self._drain_and_settle_after_press(
                        check_state, check_st
                    )
                    check_pk_raw = check_state.get("pokemon")
                    check_pk = (
                        dict(check_pk_raw)
                        if isinstance(check_pk_raw, Mapping)
                        else {}
                    )
                    if button_started_in_dialogue and _is_free_overworld(
                        check_st, check_pk
                    ):
                        check_state, check_st = self._settle_post_dialogue_close(
                            check_state, check_st
                        )
                        check_pk_raw = check_state.get("pokemon")
                        check_pk = (
                            dict(check_pk_raw)
                            if isinstance(check_pk_raw, Mapping)
                            else {}
                        )
                    last_settled = True
                    if capture_dialogue:
                        _record_dialogue_box(
                            dialogue_recorded,
                            check_state,
                            check_st,
                            check_pk,
                            pre_call_cmp,
                        )
                    _check_ctrl, check_text = _extract_control_and_text(
                        check_st, check_pk
                    )
                    check_in_battle = _is_in_battle_state(check_st, check_pk)
                    if button_started_in_battle and not check_in_battle:
                        stopped_reason = "battle_ended"
                        break
                    if not button_started_in_battle and check_in_battle:
                        stopped_reason = "battle_started"
                        break
                    if _has_active_menu_cursor(
                        check_state, check_st, check_pk, check_text
                    ):
                        stopped_reason = "menu_opened"
                        break
                    if button_started_in_dialogue and _is_free_overworld(
                        check_st, check_pk
                    ):
                        dialogue_closed_in_batch = True
                elif started_in_dialogue:
                    if button in {"A", "B"} and button_started_in_dialogue:
                        check_state = self._env.state()
                        check_st_raw = check_state.get("status")
                        check_st = (
                            dict(check_st_raw)
                            if isinstance(check_st_raw, Mapping)
                            else self._env.status()
                        )
                        check_pk_raw = check_state.get("pokemon")
                        check_pk = (
                            dict(check_pk_raw)
                            if isinstance(check_pk_raw, Mapping)
                            else {}
                        )
                        if _is_free_overworld(check_st, check_pk):
                            dialogue_closed_in_batch = True
                    elif dialogue_closed_in_batch and button != "B":
                        dialogue_closed_in_batch = False
        last_button = pressed[-1] if pressed else None
        if settle and not last_settled:
            after_state = self._env.state()
            after_status_raw = after_state.get("status")
            after_status_dict = (
                dict(after_status_raw)
                if isinstance(after_status_raw, Mapping)
                else self._env.status()
            )
            if (
                last_button in {"A", "B"}
                or started_in_overworld
                or _is_empty_transition(after_state, after_status_dict)
            ):
                settled_state, after = self._drain_and_settle_after_press(
                    after_state, after_status_dict
                )
                if last_button in {"A", "B"} and last_button_started_in_dialogue:
                    after_pk_raw = settled_state.get("pokemon")
                    after_pk = (
                        dict(after_pk_raw)
                        if isinstance(after_pk_raw, Mapping)
                        else {}
                    )
                    if _is_free_overworld(after, after_pk):
                        settled_state, after = self._settle_post_dialogue_close(
                            settled_state, after
                        )
                        after_pk_raw = settled_state.get("pokemon")
                        after_pk = (
                            dict(after_pk_raw)
                            if isinstance(after_pk_raw, Mapping)
                            else {}
                        )
                        if (
                            not last_button_started_in_battle
                            and _is_in_battle_state(after, after_pk)
                        ):
                            stopped_reason = "battle_started"
            else:
                after = after_status_dict
        else:
            after = self._env.status()
        self._env.record_tile_visit(after)
        x, y = self._env.position(after)
        result: dict[str, Any] = {
            "pressed": pressed,
            "position": {
                "x": x,
                "y": y,
                "map": after.get("map_id"),
                "map_name": after.get("map_name"),
            },
            "entered_new_map": after.get("map_id") != start_map,
            "in_battle": bool(after.get("battle")),
        }
        if stopped_reason is not None:
            result["stopped_reason"] = stopped_reason
        if capture_dialogue:
            dialogue_seen = _finalize_dialogue_seen(
                dialogue_recorded, after.get("screen_text")
            )
            if dialogue_seen:
                result["dialogue_seen"] = dialogue_seen
        return result

    def tool_wait(self, frames: int = DEFAULT_WAIT_FRAMES) -> dict[str, Any]:
        start_map = self._env.status().get("map_id")
        clamped = clamp_wait_frames(frames)
        self._env.sequence([{"type": "wait", "frames": clamped}])
        after = self._env.status()
        self._env.record_tile_visit(after)
        x, y = self._env.position(after)
        return {
            "waited_frames": clamped,
            "position": {
                "x": x,
                "y": y,
                "map": after.get("map_id"),
                "map_name": after.get("map_name"),
            },
            "entered_new_map": after.get("map_id") != start_map,
            "in_battle": bool(after.get("battle")),
        }

    def tool_take_starter(self) -> dict[str, Any]:
        if self._env.status().get("battle"):
            return {"error": "in battle — finish the fight before picking up a ball"}
        is_frlg = self._env.status().get("map_id") == FRLG_OAKS_LAB_MAP_ID
        attempts = STARTER_ATTEMPTS_FRLG if is_frlg else STARTER_ATTEMPTS_GEN1
        wait_frames = STARTER_WAIT_FRAMES_FRLG if is_frlg else STARTER_WAIT_FRAMES_GEN1
        start_count = self.party_count()

        acquired = False
        for _ in range(attempts):
            if self.party_count() > start_count:
                acquired = True
                break
            self._env.press("A")
            self._env.sequence([{"type": "wait", "frames": wait_frames}])

        if acquired:
            for _ in range(STARTER_TRAILING_A_PRESSES):
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": wait_frames}])

        status = self._env.status()
        party = status.get("party") or []
        real = [m for m in party if (m.get("level") or 0) >= 1]
        return {
            "acquired": bool(real),
            "party": [f"{m['nickname']} Lv{m['level']}" for m in real],
            "phantom_slot": len(party) > len(real),
            "in_battle": bool(status.get("battle")),
        }

    def _interact_payload(
        self,
        *,
        ok: bool,
        state: Mapping[str, Any],
        status: Mapping[str, Any],
        error: str | None = None,
        moved: bool | None = None,
        goto_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pokemon = state.get("pokemon")
        pk = dict(pokemon) if isinstance(pokemon, Mapping) else {}
        st = dict(status)
        ax, ay = self._env.position(st)
        facing_raw = st.get("facing")
        facing = (
            facing_raw
            if isinstance(facing_raw, str) and facing_raw
            else self._env.facing_direction()
        )
        in_front = resolve_in_front(
            st,
            ax,
            ay,
            facing,
            include_cut_trees=self._env.eval_mode(),
        )
        control = st.get("control")
        if not isinstance(control, str) or not control:
            control = classify_control(pk, st)
        payload: dict[str, Any] = {
            "ok": ok,
            "pos": {
                "x": ax,
                "y": ay,
                "map": st.get("map_id"),
                "map_name": st.get("map_name"),
            },
            "facing": facing,
            "in_front": in_front,
            "control": control,
            "screen_text": st.get("screen_text"),
        }
        menu = st.get("menu")
        if menu is not None:
            payload["menu"] = menu
        if moved is not None:
            payload["moved"] = moved
        if goto_result is not None:
            payload["goto_result"] = goto_result
        if error is not None:
            payload["error"] = error
        return payload

    def _drain_empty_transition_tracked(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        return _drain_empty_transition_tracked_fn(
            self._env.state,
            self._env.status,
            self._env.sequence,
            self._env.should_stop,
            state,
            status,
        )

    def _drain_empty_transition(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        state, status, _exhausted = self._drain_empty_transition_tracked(state, status)
        return state, status

    def _settle_interact_dialogue(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return _settle_dialogue_text_fn(
            self._env.state,
            self._env.status,
            self._env.sequence,
            self._env.should_stop,
            state,
            status,
        )

    def _drain_and_settle_after_press(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return drain_and_settle_wait_only(
            self._env.state,
            self._env.status,
            self._env.sequence,
            self._env.should_stop,
            state,
            status,
        )

    def _settle_post_dialogue_close(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        pokemon_raw = state.get("pokemon")
        pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        if self._env.should_stop() or not _is_free_overworld(status, pk):
            return state, status
        prev_frame = _extract_frame(state, status)
        for _ in range(POST_DIALOGUE_CLOSE_SETTLE_POLLS):
            if self._env.should_stop():
                break
            self._env.sequence(
                [{"type": "wait", "frames": POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES}]
            )
            state = self._env.state()
            status_raw = state.get("status")
            status = (
                dict(status_raw)
                if isinstance(status_raw, Mapping)
                else self._env.status()
            )
            pokemon_raw = state.get("pokemon")
            pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
            if not _is_free_overworld(status, pk):
                return self._drain_and_settle_after_press(state, status)
            cur_frame = _extract_frame(state, status)
            if (
                prev_frame is not None
                and cur_frame is not None
                and cur_frame == prev_frame
            ):
                break
            prev_frame = cur_frame
        return state, status

    def tool_interact(
        self,
        x: int | None = None,
        y: int | None = None,
    ) -> dict[str, Any]:
        state = self._env.state()
        status = state.get("status")
        st = dict(status) if isinstance(status, Mapping) else self._env.status()
        pokemon = state.get("pokemon")
        pk = dict(pokemon) if isinstance(pokemon, Mapping) else {}
        control_before = st.get("control") or classify_control(pk, st)
        if st.get("battle") or control_before == "BATTLE" or bool(pk.get("in_battle")):
            return self._interact_payload(
                ok=False,
                state=state,
                status=st,
                error="in battle — interact is only valid in overworld or dialogue",
            )
        if control_before == "MENU":
            return self._interact_payload(
                ok=False,
                state=state,
                status=st,
                error="in menu — interact is only valid in overworld or dialogue; use press to navigate menus",
            )

        if (x is None) != (y is None):
            return self._interact_payload(
                ok=False,
                state=state,
                status=st,
                error="interact requires both x and y when coordinates are provided",
            )

        moved: bool | None = None
        goto_result: dict[str, Any] | None = None
        if x is not None and y is not None:
            if isinstance(x, bool) or isinstance(y, bool):
                return self._interact_payload(
                    ok=False,
                    state=state,
                    status=st,
                    error="interact coordinates must be integers",
                )
            try:
                tx, ty = int(x), int(y)
            except (TypeError, ValueError):
                return self._interact_payload(
                    ok=False,
                    state=state,
                    status=st,
                    error="interact coordinates must be integers",
                )
            goto_fn = self._env.tool_goto_adjacent or self._env.tool_goto
            if goto_fn is None:
                return self._interact_payload(
                    ok=False,
                    state=state,
                    status=st,
                    error="navigation unavailable for interact(x, y)",
                )
            before_map = st.get("map_id")
            start_pos = (self._env.position(st), before_map)
            goto_result = goto_fn(tx, ty)
            mid_state = self._env.state()
            mid_status_raw = mid_state.get("status")
            mid_status = (
                dict(mid_status_raw)
                if isinstance(mid_status_raw, Mapping)
                else self._env.status()
            )
            mid_pokemon_raw = mid_state.get("pokemon")
            mid_pk = dict(mid_pokemon_raw) if isinstance(mid_pokemon_raw, Mapping) else {}
            mx, my = self._env.position(mid_status)
            mid_map = mid_status.get("map_id")
            mid_pos = ((mx, my), mid_map)
            moved = mid_pos != start_pos
            mid_control = mid_status.get("control") or classify_control(mid_pk, mid_status)
            mid_facing_raw = mid_status.get("facing")
            mid_facing = (
                mid_facing_raw
                if isinstance(mid_facing_raw, str) and mid_facing_raw
                else self._env.facing_direction()
            )
            is_adjacent_facing = (
                mid_map == before_map
                and isinstance(mx, int)
                and isinstance(my, int)
                and abs(mx - tx) + abs(my - ty) == 1
                and adjacent_direction(mx, my, tx, ty) == mid_facing
            )

            abort_reason: str | None = None
            if goto_result.get("error"):
                abort_reason = str(goto_result["error"])
            elif (
                goto_result.get("in_battle")
                or mid_status.get("battle")
                or mid_control == "BATTLE"
                or bool(mid_pk.get("in_battle"))
            ):
                abort_reason = str(
                    goto_result.get("interrupted") or "interrupted by battle"
                )
            elif goto_result.get("entered_new_map") or mid_map != before_map:
                abort_reason = "entered new map before interacting"
            elif goto_result.get("no_path"):
                abort_reason = str(goto_result.get("message") or "no path to target")
            elif goto_result.get("interrupted"):
                abort_reason = str(goto_result["interrupted"])
            elif control_before == "OVERWORLD" and (
                mid_control in {"DIALOGUE", "MENU"}
                or self._env.text_box_holds_control()
            ):
                abort_reason = "dialogue or menu opened during approach"
            elif not is_adjacent_facing:
                if (
                    mid_map == before_map
                    and isinstance(mx, int)
                    and isinstance(my, int)
                    and (mx, my) == (tx, ty)
                    and not solid_goto_tile(mid_status, tx, ty)
                ):
                    abort_reason = (
                        f"({tx},{ty}) is a walkable floor tile you are standing on, "
                        "not an adjacent interactable target"
                    )
                else:
                    abort_reason = "could not reach an adjacent tile facing target"

            if abort_reason is not None:
                return self._interact_payload(
                    ok=False,
                    state=mid_state,
                    status=mid_status,
                    error=abort_reason,
                    moved=moved,
                    goto_result=goto_result,
                )

        self._press_buttons(["A"], settle=False)
        after_state = self._env.state()
        after_status_raw = after_state.get("status")
        after_status = (
            dict(after_status_raw)
            if isinstance(after_status_raw, Mapping)
            else self._env.status()
        )
        after_state, after_status = self._drain_and_settle_after_press(
            after_state, after_status
        )
        return self._interact_payload(
            ok=True,
            state=after_state,
            status=after_status,
            moved=moved,
            goto_result=goto_result,
        )
