"""Raw button press, wait, and starter-pickup action controller."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.sprites_gen1 import adjacent_direction
from env.text_gen1 import classify_control, in_front_target
from harness.memory.world import DELTA

VALID_BUTTONS: frozenset[str] = frozenset(
    {"A", "B", "UP", "DOWN", "LEFT", "RIGHT", "START", "SELECT"}
)
MAX_PRESS_BUTTONS = 6
PRESS_SETTLE_FRAMES = 30
INTERACT_SETTLE_STEP_FRAMES = 10
INTERACT_SETTLE_MAX_POLLS = 6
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


class RawActionController:
    def __init__(self, env: RawActionEnv) -> None:
        self._env = env

    def party_count(self) -> int:
        if self._env.party_count is not None:
            return self._env.party_count()
        return raw_party_count(self._env.state())

    def tool_press(self, buttons: list[str]) -> dict[str, Any]:
        start_map = self._env.status().get("map_id")
        capped = buttons[:MAX_PRESS_BUTTONS]
        for button in capped:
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
                    continue
                self._env.record_taken_warp(status_before, before_xy, direction)
                if self._env.status().get("map_id") != before_map:
                    if learn_wall:
                        self._env.forget_wall(before_map, before_xy[0], before_xy[1], button)
                    continue
                if not learn_wall:
                    continue
                after_xy = self._env.position(after_status)
                if after_xy != before_xy:
                    self._env.forget_wall(before_map, before_xy[0], before_xy[1], button)
                    continue
                if facing_before == button:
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
        after = self._env.status()
        self._env.record_tile_visit(after)
        x, y = self._env.position(after)
        return {
            "pressed": capped,
            "position": {
                "x": x,
                "y": y,
                "map": after.get("map_id"),
                "map_name": after.get("map_name"),
            },
            "entered_new_map": after.get("map_id") != start_map,
            "in_battle": bool(after.get("battle")),
        }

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
        in_front = st.get("in_front")
        if in_front is None and facing is not None and isinstance(ax, int) and isinstance(ay, int):
            objs = st.get("objects") if isinstance(st.get("objects"), list) else []
            bg_objs = st.get("bg_objects") if isinstance(st.get("bg_objects"), list) else []
            in_front = in_front_target(
                x=ax,
                y=ay,
                facing=facing,
                objects=objs,
                bg_objects=bg_objs,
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

    def _settle_interact_dialogue(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        def _extract_mode(
            st_dict: Mapping[str, Any], pk_dict: Mapping[str, Any]
        ) -> tuple[str | None, str]:
            ctrl = st_dict.get("control")
            if not isinstance(ctrl, str) or not ctrl:
                ctrl = classify_control(dict(pk_dict), dict(st_dict))
            raw_text = st_dict.get("screen_text")
            text = raw_text if isinstance(raw_text, str) else ""
            return ctrl, text

        def _is_dialogue_active(
            st_dict: Mapping[str, Any],
            pk_dict: Mapping[str, Any],
            ctrl: str | None,
            text: str,
        ) -> bool:
            if st_dict.get("battle") or bool(pk_dict.get("in_battle")) or ctrl == "BATTLE":
                return False
            if st_dict.get("menu") is not None or ctrl == "MENU":
                return False
            if ctrl == "OVERWORLD":
                return False
            return ctrl == "DIALOGUE" or bool(text.strip())

        pokemon_raw = state.get("pokemon")
        pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        ctrl, last_text = _extract_mode(status, pk)
        if not _is_dialogue_active(status, pk, ctrl, last_text) or "▼" in last_text:
            return state, status

        stable = 0
        for _ in range(INTERACT_SETTLE_MAX_POLLS):
            self._env.sequence([{"type": "wait", "frames": INTERACT_SETTLE_STEP_FRAMES}])
            state = self._env.state()
            status_raw = state.get("status")
            status = (
                dict(status_raw)
                if isinstance(status_raw, Mapping)
                else self._env.status()
            )
            pokemon_raw = state.get("pokemon")
            pk = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
            ctrl, cur_text = _extract_mode(status, pk)
            if not _is_dialogue_active(status, pk, ctrl, cur_text) or "▼" in cur_text:
                break
            if cur_text == last_text:
                stable += 1
                if stable >= 2:
                    break
            else:
                stable = 0
                last_text = cur_text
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

        self.tool_press(["A"])
        after_state = self._env.state()
        after_status_raw = after_state.get("status")
        after_status = (
            dict(after_status_raw)
            if isinstance(after_status_raw, Mapping)
            else self._env.status()
        )
        after_state, after_status = self._settle_interact_dialogue(
            after_state, after_status
        )
        return self._interact_payload(
            ok=True,
            state=after_state,
            status=after_status,
            moved=moved,
            goto_result=goto_result,
        )
