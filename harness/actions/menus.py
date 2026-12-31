"""Gen 1 overworld semantic menu drivers (use_item, party_action, shop, pc_pokemon)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from harness.actions.battle import (
    bag_item_quantity,
    normalize_item_name,
    real_party,
    two_option_menu_ready,
)
from harness.runtime.autoplay import gen1_rom_loaded, label_int

MENU_SETTLE_FRAMES = 20
MENU_CURSOR_FRAMES = 15
MAX_OPEN_START_POLLS = 8
MAX_START_CURSOR_STEPS = 12
MAX_LIST_SCROLL_STEPS = 60
MAX_PARTY_CURSOR_STEPS = 12
MAX_SUBMENU_POLLS = 12
MAX_TEXT_ADVANCE_POLLS = 24
MAX_BACKOUT_PRESSES = 10
MAX_QUANTITY_STEPS = 105
MAX_FLY_STEPS = 24
MAX_CLERK_GREETING_POLLS = 12
MAX_PC_OPEN_POLLS = 16
MAX_PC_BOX_NUM = 12
SHOP_TEXT_SETTLE_STEP_FRAMES = 10
SHOP_TEXT_SETTLE_MAX_POLLS = 20

GEN1_FIELD_MOVES: dict[str, str] = {
    "cut": "CUT",
    "surf": "SURF",
    "strength": "STRENGTH",
    "flash": "FLASH",
    "fly": "FLY",
    "dig": "DIG",
    "teleport": "TELEPORT",
    "softboiled": "SOFTBOILED",
}

_TM_HM_CODE_RE = re.compile(r"^(hm|tm)0?(\d{1,2})$", re.IGNORECASE)
_TM_HM_PREFIX_RE = re.compile(r"^(hm|tm)0?(\d{1,2})", re.IGNORECASE)
_INCOMPATIBLE_RE = re.compile(
    r"(?i)(?:not\s+compatible|not\s+able\s+to\s+learn|can'?t\s+learn|cannot\s+learn|unable\s+to\s+learn)"
)
_FORGET_MOVE_RE = re.compile(
    r"(?i)(?:trying\s+to\s+learn|delete\s+a\s+move|which\s+move\s+should|make\s+room\s+for|should\s+a\s+move\s+be\s+forgotten)"
)
_NO_EFFECT_RE = re.compile(
    r"(?i)(?:won'?t\s+have\s+any\s+effect|isn'?t\s+the\s+time|can'?t\s+use|cannot\s+use|had\s+no\s+effect|already\s+knows)"
)
_TM_TEACH_PROMPT_RE = re.compile(
    r"(?i)(?:booted\s+up\s+a\s+(?:tm|hm)|teach\s+.+\s+to\s+a\s+|contained\s+)"
)
_FIELD_MOVE_REJECT_RE = re.compile(
    r"(?i)(?:new\s+badge\s+is\s+required|badge\s+is\s+required|"
    r"isn'?t\s+anything\s+to\s+cut|nothing\s+to\s+cut|"
    r"can'?t\s+use\s+(?:that|[a-z]+)\s+(?:here|now)|cannot\s+use\s+(?:that|[a-z]+)\s+(?:here|now)|"
    r"isn'?t\s+the\s+time|not\s+enough\s+hp|won'?t\s+have\s+any\s+effect|"
    r"can'?t\s+(?:fly|dig|surf|teleport|flash|cut|strength)\b)"
)
_MART_PRICE_RE = re.compile(r"^(.+?)\s+[¥₽]\s*([\d,]+)\s*$")
_MART_NO_MONEY_RE = re.compile(r"(?i)(?:don'?t\s+have\s+enough\s+money|not\s+enough\s+money)")
_MART_BAG_FULL_RE = re.compile(r"(?i)(?:can'?t\s+carry\s+any\s+more|bag\s+is\s+full|no\s+more\s+room)")
_MART_CANT_SELL_RE = re.compile(r"(?i)(?:can'?t\s+put\s+a\s+price|can'?t\s+buy\s+that|can'?t\s+sell)")
_PC_EMPTY_RE = re.compile(r"(?i)(?:there'?s\s+nothing\s+here|no\s+(?:#|pk|pok[eé])mon)")
_PC_BOX_FULL_RE = re.compile(r"(?i)(?:box\s+is\s+full|can'?t\s+deposit|no\s+more\s+room)")
_PC_SAVE_PROMPT_RE = re.compile(r"(?i)(?:change\s+a\s+(?:#|pk|pok[eé])mon\s+box|data\s+will\s+be\s+saved|is\s+that\s+okay)")
_PC_MON_ROW_RE = re.compile(r"^([A-Z0-9♀♂.' -]{1,12}?)\s+((?::?L|LV)\s*\d+)$", re.IGNORECASE)
_PC_TOP_CMDS = frozenset(
    {
        "WITHDRAW PKMN",
        "DEPOSIT PKMN",
        "RELEASE PKMN",
        "CHANGE BOX",
        "SEE YA!",
        "LOG OFF",
        "CANCEL",
        "WITHDRAW",
        "DEPOSIT",
        "RELEASE",
    }
)


def normalize_screen_text(text: Any) -> str:
    if not isinstance(text, str) or not text:
        return ""
    return " ".join(text.replace("/", " ").split())


def _canonical_tm_hm(norm: str) -> str | None:
    match = _TM_HM_PREFIX_RE.match(norm)
    if match is None:
        return None
    kind = match.group(1).lower()
    num = int(match.group(2))
    return f"{kind}{num:02d}"


def item_names_match(candidate: str, target: str) -> bool:
    norm_c = normalize_item_name(candidate)
    norm_t = normalize_item_name(target)
    if not norm_c or not norm_t:
        return False
    if norm_c == norm_t:
        return True
    code_c = _canonical_tm_hm(norm_c)
    code_t = _canonical_tm_hm(norm_t)
    if code_c is not None and code_t is not None and code_c == code_t:
        if _TM_HM_CODE_RE.fullmatch(norm_c) or _TM_HM_CODE_RE.fullmatch(norm_t):
            return True
    return False


def find_overworld_bag_item(
    bag: list[Any] | None, item_name: str
) -> tuple[int, dict[str, Any]] | None:
    if not isinstance(bag, list) or not item_name.strip():
        return None
    for index, entry in enumerate(bag):
        if not isinstance(entry, dict):
            continue
        qty = entry.get("quantity")
        if isinstance(qty, int) and qty <= 0:
            continue
        entry_name = entry.get("name")
        if isinstance(entry_name, str) and item_names_match(entry_name, item_name):
            return index, entry
    return None


def _parse_int_arg(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _control_mode(status: Mapping[str, Any], pokemon: Mapping[str, Any]) -> str:
    raw = status.get("control")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().upper()
    if status.get("battle") or label_int(pokemon, "in_battle"):
        return "BATTLE"
    if isinstance(status.get("menu"), Mapping):
        return "MENU"
    if status.get("screen_text"):
        return "DIALOGUE"
    return "OVERWORLD"


def _menu_dict(status: Mapping[str, Any]) -> dict[str, Any] | None:
    menu = status.get("menu")
    return dict(menu) if isinstance(menu, Mapping) else None


def _menu_items(menu: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(menu, Mapping):
        return []
    raw = menu.get("items")
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]


def _menu_cursor(menu: Mapping[str, Any] | None, pokemon: Mapping[str, Any]) -> int:
    if isinstance(menu, Mapping) and isinstance(menu.get("cursor"), int):
        return int(menu["cursor"])
    raw = label_int(pokemon, "menu_state")
    return raw if isinstance(raw, int) and raw >= 0 else 0


def _menu_scroll(menu: Mapping[str, Any] | None, pokemon: Mapping[str, Any]) -> int:
    if isinstance(menu, Mapping) and isinstance(menu.get("scroll_offset"), int):
        return int(menu["scroll_offset"])
    raw = label_int(pokemon, "list_scroll_offset")
    return raw if isinstance(raw, int) and raw >= 0 else 0


def _is_in_battle(status: Mapping[str, Any], pokemon: Mapping[str, Any]) -> bool:
    return bool(status.get("battle")) or bool(label_int(pokemon, "in_battle"))


def _is_bag_use_submenu(menu: Mapping[str, Any] | None) -> int | None:
    if not isinstance(menu, Mapping) or menu.get("scroll_offset") is not None:
        return None
    items = [item.upper() for item in _menu_items(menu)]
    if "USE" in items and set(items) <= {"USE", "TOSS", "CANCEL", "GIVE"}:
        return items.index("USE")
    return None


def _is_bag_scroll_list(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping) or _is_bag_use_submenu(menu) is not None:
        return False
    return menu.get("kind") == "bag"


def _is_party_roster_menu(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping) or menu.get("kind") != "party":
        return False
    items = [item.upper() for item in _menu_items(menu)]
    if any(token in {"SWITCH", "STATS", "SUMMARY"} for token in items):
        return False
    return True


def _is_party_submenu(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping):
        return False
    items = [item.upper() for item in _menu_items(menu)]
    return bool({"SWITCH", "STATS"} <= set(items) or {"SWITCH", "SUMMARY"} <= set(items) or {"SWITCH", "CANCEL"} <= set(items))


def _is_mart_top_menu(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping):
        return False
    items = {item.upper() for item in _menu_items(menu)}
    return {"BUY", "SELL"} <= items


def _is_mart_buy_list(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping):
        return False
    if _is_mart_top_menu(menu):
        return False
    if menu.get("kind") == "mart":
        return True
    items = _menu_items(menu)
    return any(_MART_PRICE_RE.match(item) for item in items)


def _is_pc_main_menu(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping):
        return False
    items = [item.upper() for item in _menu_items(menu)]
    return any("'S PC" in item for item in items)


def _is_bills_pc_menu(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping):
        return False
    items = {item.upper() for item in _menu_items(menu)}
    return "WITHDRAW PKMN" in items or "DEPOSIT PKMN" in items


def _is_pc_box_list(menu: Mapping[str, Any] | None) -> bool:
    if not isinstance(menu, Mapping) or menu.get("kind") != "pc":
        return False
    if _is_pc_main_menu(menu) or _is_bills_pc_menu(menu):
        return False
    items = [item.upper() for item in _menu_items(menu)]
    if items and set(items) <= {"WITHDRAW", "DEPOSIT", "STATS", "SUMMARY", "CANCEL"} and "CANCEL" in items and any(
        k in items for k in ("WITHDRAW", "DEPOSIT")
    ):
        return False
    return True


@dataclass(frozen=True)
class MenuActionEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    should_stop: Callable[[], bool]
    two_option_menu_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready
    on_screen_observed: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None


class MenuActionController:
    """Mechanic-faithful Gen 1 overworld menu driver using real button presses."""

    def __init__(self, env: MenuActionEnv) -> None:
        self._env = env

    def _poll_state(self) -> dict[str, Any]:
        state = self._env.state()
        status = state.get("status")
        pokemon = state.get("pokemon")
        if self._env.on_screen_observed is not None and isinstance(status, dict):
            try:
                self._env.on_screen_observed(
                    status, pokemon if isinstance(pokemon, dict) else {}
                )
            except Exception:
                pass
        return state

    def _press_menu(self, button: str, frames: int = MENU_SETTLE_FRAMES) -> dict[str, Any]:
        self._env.press(button)
        self._env.sequence([{"type": "wait", "frames": frames}])
        return self._poll_state()

    def _is_yes_no(self, status: Mapping[str, Any], pokemon: Mapping[str, Any]) -> bool:
        menu = _menu_dict(status)
        if menu is not None:
            return menu.get("kind") == "yes_no"
        if _control_mode(status, pokemon) == "DIALOGUE":
            return False
        return bool(self._env.two_option_menu_ready(pokemon))

    def _select_yes_no(self, *, yes: bool = True) -> dict[str, Any]:
        target = 0 if yes else 1
        state = self._poll_state()
        for _ in range(4):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if not self._is_yes_no(status, pokemon):
                break
            cursor = _menu_cursor(_menu_dict(status), pokemon)
            if cursor == target:
                return self._press_menu("A")
            state = self._press_menu("UP" if cursor > target else "DOWN", frames=MENU_CURSOR_FRAMES)
        return state

    def _back_out_to_overworld(self, max_presses: int = MAX_BACKOUT_PRESSES) -> dict[str, Any]:
        state = self._poll_state()
        for _ in range(max_presses):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                break
            if _control_mode(status, pokemon) == "OVERWORLD" and _menu_dict(status) is None:
                break
            state = self._press_menu("B")
        return state

    def _open_start_menu(self) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        for _ in range(MAX_OPEN_START_POLLS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if menu is not None and menu.get("kind") == "start":
                return True, state, None
            if _control_mode(status, pokemon) == "OVERWORLD":
                state = self._press_menu("START")
                continue
            return False, state, f"start menu did not open (control={_control_mode(status, pokemon)})"
        return False, state, "start menu did not open"

    def _select_start_entry(self, entry_matcher: Callable[[str], bool]) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        for _ in range(MAX_START_CURSOR_STEPS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if menu is None or menu.get("kind") != "start":
                return False, state, "start menu closed unexpectedly"
            items = _menu_items(menu)
            cursor = _menu_cursor(menu, pokemon)
            selected = str(menu.get("selected") or "").strip()
            if selected and entry_matcher(selected):
                state = self._press_menu("A")
                return True, state, None
            target_idx = next((i for i, label in enumerate(items) if entry_matcher(label)), None)
            if target_idx is None:
                return False, state, f"entry not found in START menu ({', '.join(items)})"
            if cursor == target_idx:
                state = self._press_menu("A")
                return True, state, None
            state = self._press_menu("DOWN" if cursor < target_idx else "UP", frames=MENU_CURSOR_FRAMES)
        return False, state, "could not reach START menu entry"

    def _select_fixed_menu_entry(
        self,
        matcher: Callable[[str], bool],
        *,
        allowed_kinds: frozenset[str] | None = None,
        max_steps: int = MAX_SUBMENU_POLLS,
    ) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        for _ in range(max_steps):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if menu is None:
                return False, state, "expected menu closed"
            if allowed_kinds is not None and menu.get("kind") not in allowed_kinds:
                return False, state, f"unexpected menu kind '{menu.get('kind')}'"
            items = _menu_items(menu)
            cursor = _menu_cursor(menu, pokemon)
            selected = str(menu.get("selected") or "").strip()
            if selected and matcher(selected):
                state = self._press_menu("A")
                return True, state, None
            target_idx = next((i for i, label in enumerate(items) if matcher(label)), None)
            if target_idx is None:
                return False, state, f"option not found in menu ({', '.join(items)})"
            if cursor == target_idx:
                state = self._press_menu("A")
                return True, state, None
            state = self._press_menu("DOWN" if cursor < target_idx else "UP", frames=MENU_CURSOR_FRAMES)
        return False, state, "could not reach menu option"

    def _move_party_cursor(self, target_index: int) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        for _ in range(MAX_PARTY_CURSOR_STEPS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if not _is_party_roster_menu(menu):
                return False, state, "party menu closed unexpectedly"
            cursor = _menu_cursor(menu, pokemon)
            if cursor == target_index:
                return True, state, None
            state = self._press_menu("DOWN" if cursor < target_index else "UP", frames=MENU_CURSOR_FRAMES)
        return False, state, f"could not move party cursor to slot {target_index + 1}"

    def _scroll_bag_and_select(
        self, canonical_name: str, bag_slot_index: int
    ) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        scan_dir = "DOWN"
        for _ in range(MAX_LIST_SCROLL_STEPS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if not _is_bag_scroll_list(menu):
                return False, state, "bag menu closed unexpectedly"
            items = _menu_items(menu)
            cursor = _menu_cursor(menu, pokemon)
            scroll = _menu_scroll(menu, pokemon)
            selected = str(menu.get("selected") or "").strip() if menu else ""
            if selected and item_names_match(selected, canonical_name):
                state = self._press_menu("A")
                return True, state, None
            visible_match = next(
                (i for i, label in enumerate(items) if item_names_match(label, canonical_name)),
                None,
            )
            if visible_match is not None:
                state = self._press_menu(
                    "DOWN" if cursor < visible_match else "UP", frames=MENU_CURSOR_FRAMES
                )
                continue
            abs_idx = scroll + cursor
            if abs_idx < bag_slot_index:
                state = self._press_menu("DOWN", frames=MENU_CURSOR_FRAMES)
            elif abs_idx > bag_slot_index:
                state = self._press_menu("UP", frames=MENU_CURSOR_FRAMES)
            else:
                if normalize_item_name(selected) == "cancel":
                    scan_dir = "UP"
                elif scroll == 0 and cursor == 0:
                    scan_dir = "DOWN"
                state = self._press_menu(scan_dir, frames=MENU_CURSOR_FRAMES)
        return False, state, f"could not locate '{canonical_name}' in bag menu"

    def _use_item_result(
        self,
        *,
        ok: bool,
        item: str,
        target_slot: int | None,
        bag_qty_before: int,
        bag_qty_after: int,
        state: Mapping[str, Any],
        error: str | None = None,
        incompatible: bool | None = None,
        needs_move_choice: bool | None = None,
        screen_text_override: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        result: dict[str, Any] = {
            "ok": ok,
            "item": item,
            "target_slot": target_slot,
            "bag_qty_before": bag_qty_before,
            "bag_qty_after": bag_qty_after,
            "screen_text": screen_text_override if screen_text_override is not None else status.get("screen_text"),
            "control": _control_mode(status, pokemon),
            "menu": _menu_dict(status),
        }
        if incompatible is not None:
            result["incompatible"] = incompatible
        if needs_move_choice is not None:
            result["needs_move_choice"] = needs_move_choice
        if error is not None:
            result["error"] = error
        return result

    def tool_use_item(
        self, item_name: str, target_slot: int | None = None
    ) -> dict[str, Any]:
        state = self._poll_state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        cleaned = item_name.strip() if isinstance(item_name, str) else ""

        if not gen1_rom_loaded(state):
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error="use_item requires a Gen 1 ROM",
            )
        if _is_in_battle(status, pokemon):
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error="cannot use overworld use_item during battle — use battle_use_item",
            )
        control = _control_mode(status, pokemon)
        if control == "DIALOGUE":
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error="cannot open bag while dialogue is active",
            )
        init_menu = _menu_dict(status)
        if init_menu is not None and init_menu.get("kind") not in {"start", "bag"}:
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error=f"cannot open bag from active '{init_menu.get('kind')}' menu",
            )
        if self._is_yes_no(status, pokemon):
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error="cannot open bag while a yes_no prompt is active",
            )
        if not cleaned:
            return self._use_item_result(
                ok=False, item="", target_slot=None, bag_qty_before=0, bag_qty_after=0,
                state=state, error="item_name must be a non-empty string",
            )

        parsed_target: int | None = None
        if target_slot is not None:
            parsed_target = _parse_int_arg(target_slot)
            if parsed_target is None:
                return self._use_item_result(
                    ok=False, item=cleaned, target_slot=None, bag_qty_before=0, bag_qty_after=0,
                    state=state, error="target_slot must be an integer between 1 and 6",
                )
            party_count = len(real_party(status))
            if parsed_target < 1 or parsed_target > 6 or (party_count > 0 and parsed_target > party_count) or party_count == 0:
                return self._use_item_result(
                    ok=False, item=cleaned, target_slot=parsed_target, bag_qty_before=0, bag_qty_after=0,
                    state=state, error=f"invalid target_slot {parsed_target} (party has {party_count} Pokemon)",
                )

        raw_bag = status.get("bag")
        bag: list[Any] = raw_bag if isinstance(raw_bag, list) else []
        found = find_overworld_bag_item(bag, cleaned)
        if found is None:
            available = [
                str(entry.get("name"))
                for entry in bag
                if isinstance(entry, dict) and entry.get("name") and (entry.get("quantity") or 0) > 0
            ]
            avail_text = ", ".join(available) if available else "empty"
            return self._use_item_result(
                ok=False, item=cleaned, target_slot=parsed_target, bag_qty_before=0, bag_qty_after=0,
                state=state, error=f"item '{cleaned}' not in bag (available: {avail_text})",
            )

        bag_slot_index, bag_entry = found
        canonical_name = str(bag_entry.get("name") or cleaned)
        item_id = bag_entry.get("id")
        bag_qty_before = int(bag_entry.get("quantity") or 0)

        def _qty_after(st: Mapping[str, Any]) -> int:
            return bag_item_quantity(st.get("status") or {}, canonical_name, item_id)

        if not _is_bag_scroll_list(init_menu):
            if init_menu is None or init_menu.get("kind") != "start":
                ok_start, state, err = self._open_start_menu()
                if not ok_start:
                    return self._use_item_result(
                        ok=False, item=canonical_name, target_slot=parsed_target,
                        bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                        state=state, error=err,
                    )
            ok_item, state, err = self._select_start_entry(lambda s: s.upper() == "ITEM")
            if not ok_item:
                state = self._back_out_to_overworld()
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error=err,
                )

        ok_scroll, state, err = self._scroll_bag_and_select(canonical_name, bag_slot_index)
        if not ok_scroll:
            state = self._back_out_to_overworld()
            return self._use_item_result(
                ok=False, item=canonical_name, target_slot=parsed_target,
                bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                state=state, error=err,
            )

        use_idx = _is_bag_use_submenu(_menu_dict(state.get("status") or {}))
        if use_idx is not None:
            ok_use, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "USE")
            if not ok_use:
                state = self._back_out_to_overworld()
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error=err,
                )

        used_party_target = False
        last_text: str | None = None
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error="stopped",
                )
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error="interrupted by battle",
                )
            screen_text = status.get("screen_text")
            if isinstance(screen_text, str) and screen_text.strip():
                last_text = screen_text
            norm_text = normalize_screen_text(screen_text)
            menu = _menu_dict(status)

            if norm_text and _FORGET_MOVE_RE.search(norm_text):
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, needs_move_choice=True,
                    error="Pokemon already knows 4 moves — choose which move to forget manually",
                    screen_text_override=str(screen_text),
                )
            if menu is not None and menu.get("kind") == "move_list":
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, needs_move_choice=True,
                    error="Pokemon already knows 4 moves — choose which move to forget manually",
                )

            if norm_text and _INCOMPATIBLE_RE.search(norm_text):
                incompat_text = str(screen_text)
                state = self._back_out_to_overworld()
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, incompatible=True,
                    error=incompat_text, screen_text_override=incompat_text,
                )

            if norm_text and _NO_EFFECT_RE.search(norm_text):
                reject_text = str(screen_text)
                state = self._back_out_to_overworld()
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error=reject_text, screen_text_override=reject_text,
                )

            if self._is_yes_no(status, pokemon):
                if norm_text and _TM_TEACH_PROMPT_RE.search(norm_text) and not used_party_target:
                    state = self._select_yes_no(yes=True)
                    continue
                if used_party_target:
                    return self._use_item_result(
                        ok=False, item=canonical_name, target_slot=parsed_target,
                        bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                        state=state, needs_move_choice=True,
                        error="stopped at confirmation prompt after selecting party member",
                    )
                return self._use_item_result(
                    ok=False, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, error="unexpected yes_no prompt while using item",
                )

            if _is_party_roster_menu(menu):
                if used_party_target:
                    state = self._back_out_to_overworld()
                    return self._use_item_result(
                        ok=True, item=canonical_name, target_slot=parsed_target,
                        bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                        state=state, screen_text_override=last_text,
                    )
                if parsed_target is None:
                    state = self._back_out_to_overworld()
                    return self._use_item_result(
                        ok=False, item=canonical_name, target_slot=None,
                        bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                        state=state, error="target_slot is required for this item",
                    )
                ok_cur, state, err = self._move_party_cursor(parsed_target - 1)
                if not ok_cur:
                    state = self._back_out_to_overworld()
                    return self._use_item_result(
                        ok=False, item=canonical_name, target_slot=parsed_target,
                        bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                        state=state, error=err,
                    )
                used_party_target = True
                state = self._press_menu("A")
                continue

            if _is_bag_scroll_list(menu) or (menu is not None and menu.get("kind") == "start"):
                state = self._back_out_to_overworld()
                return self._use_item_result(
                    ok=True, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, screen_text_override=last_text,
                )

            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                return self._use_item_result(
                    ok=True, item=canonical_name, target_slot=parsed_target,
                    bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
                    state=state, screen_text_override=last_text,
                )

            state = self._press_menu("A")

        return self._use_item_result(
            ok=False, item=canonical_name, target_slot=parsed_target,
            bag_qty_before=bag_qty_before, bag_qty_after=_qty_after(state),
            state=state, error="item usage did not settle within poll limit",
            screen_text_override=last_text,
        )

    @staticmethod
    def _known_field_moves(mon: Mapping[str, Any]) -> list[str]:
        raw_moves = mon.get("moves")
        if not isinstance(raw_moves, list):
            return []
        found: list[str] = []
        for entry in raw_moves:
            raw_name = entry.get("name") if isinstance(entry, Mapping) else entry
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            canonical = GEN1_FIELD_MOVES.get(normalize_item_name(raw_name))
            if canonical and canonical not in found:
                found.append(canonical)
        return found

    @staticmethod
    def _party_order(status: Mapping[str, Any]) -> list[str]:
        return [
            str(mon.get("species") or mon.get("nickname") or "")
            for mon in real_party(status)
        ]

    def _party_action_result(
        self,
        *,
        ok: bool,
        action: str,
        slot: int,
        state: Mapping[str, Any],
        second_slot: int | None = None,
        move: str | None = None,
        error: str | None = None,
        screen_text_override: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        result: dict[str, Any] = {
            "ok": ok,
            "action": action,
            "slot": slot,
            "screen_text": screen_text_override if screen_text_override is not None else status.get("screen_text"),
            "control": _control_mode(status, pokemon),
        }
        if action == "switch":
            result["second_slot"] = second_slot
            result["party_order_after"] = self._party_order(status)
        else:
            result["move"] = move
            if second_slot is not None:
                result["second_slot"] = second_slot
        if error is not None:
            result["error"] = error
        return result

    def tool_party_action(
        self,
        action: str,
        slot: int,
        second_slot: int | None = None,
        move_name: str | None = None,
        fly_destination: str | None = None,
    ) -> dict[str, Any]:
        state = self._poll_state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        act = action.strip().lower() if isinstance(action, str) else ""
        parsed_slot = _parse_int_arg(slot)
        slot_val = parsed_slot if parsed_slot is not None else 0

        if not gen1_rom_loaded(state):
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error="party_action requires a Gen 1 ROM",
            )
        if _is_in_battle(status, pokemon):
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error="cannot use overworld party_action during battle — use battle_switch",
            )
        if _control_mode(status, pokemon) == "DIALOGUE":
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error="cannot open party menu while dialogue is active",
            )
        init_menu = _menu_dict(status)
        if init_menu is not None and init_menu.get("kind") not in {"start", "party"}:
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error=f"cannot open party menu from active '{init_menu.get('kind')}' menu",
            )
        if self._is_yes_no(status, pokemon):
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error="cannot open party menu while a yes_no prompt is active",
            )
        if act not in {"switch", "field_move"}:
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error="action must be 'switch' or 'field_move'",
            )

        party = real_party(status)
        party_count = len(party)
        if parsed_slot is None or parsed_slot < 1 or parsed_slot > party_count:
            return self._party_action_result(
                ok=False, action=act, slot=slot_val, second_slot=second_slot,
                state=state, error=f"invalid slot {slot} (party has {party_count} Pokemon)",
            )

        parsed_second: int | None = None
        chosen_move: str | None = None
        if act == "switch":
            parsed_second = _parse_int_arg(second_slot)
            if parsed_second is None or parsed_second < 1 or parsed_second > party_count:
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                    state=state, error=f"invalid second_slot {second_slot} (party has {party_count} Pokemon)",
                )
            if parsed_second == parsed_slot:
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                    state=state, error="second_slot must differ from slot",
                )
        else:
            known = self._known_field_moves(party[parsed_slot - 1])
            mon_label = str(party[parsed_slot - 1].get("species") or f"slot {parsed_slot}")
            if move_name is not None and str(move_name).strip():
                wanted_canon = GEN1_FIELD_MOVES.get(normalize_item_name(str(move_name)))
                if wanted_canon is None:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, move=str(move_name).strip(),
                        state=state, error=f"'{move_name}' is not a Gen 1 field move",
                    )
                if wanted_canon not in known:
                    known_str = ", ".join(known) if known else "none"
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, move=wanted_canon,
                        state=state, error=f"{mon_label} (slot {parsed_slot}) does not know {wanted_canon} (known field moves: {known_str})",
                    )
                chosen_move = wanted_canon
            else:
                if not known:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, move=None,
                        state=state, error=f"{mon_label} (slot {parsed_slot}) knows no field moves",
                    )
                if len(known) > 1:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, move=None,
                        state=state, error=f"{mon_label} (slot {parsed_slot}) knows multiple field moves ({', '.join(known)}) — specify move_name",
                    )
                chosen_move = known[0]
            if chosen_move == "SOFTBOILED":
                if second_slot is None:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, second_slot=None,
                        move=chosen_move, state=state,
                        error="second_slot is required for SOFTBOILED",
                    )
                parsed_second = _parse_int_arg(second_slot)
                if parsed_second is None or parsed_second < 1 or parsed_second > party_count:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                        move=chosen_move, state=state,
                        error=f"invalid second_slot {second_slot} (party has {party_count} Pokemon)",
                    )
                if parsed_second == parsed_slot:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                        move=chosen_move, state=state,
                        error="second_slot must differ from slot for SOFTBOILED",
                    )

        if not _is_party_roster_menu(init_menu):
            if init_menu is None or init_menu.get("kind") != "start":
                ok_start, state, err = self._open_start_menu()
                if not ok_start:
                    return self._party_action_result(
                        ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                        move=chosen_move, state=state, error=err,
                    )
            ok_pkmn, state, err = self._select_start_entry(
                lambda s: normalize_item_name(s) in {"pokemon", "pkmn"}
            )
            if not ok_pkmn:
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                    move=chosen_move, state=state, error=err,
                )

        ok_cur, state, err = self._move_party_cursor(parsed_slot - 1)
        if not ok_cur:
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                move=chosen_move, state=state, error=err,
            )

        state = self._press_menu("A")
        if act == "switch":
            assert parsed_second is not None
            ok_sw, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "SWITCH")
            if not ok_sw:
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                    state=state, error=err,
                )
            ok_cur2, state, err = self._move_party_cursor(parsed_second - 1)
            if not ok_cur2:
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                    state=state, error=err,
                )
            state = self._press_menu("A")
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=True, action=act, slot=parsed_slot, second_slot=parsed_second, state=state,
            )

        assert chosen_move is not None
        ok_fm, state, err = self._select_fixed_menu_entry(
            lambda s: normalize_item_name(s) == normalize_item_name(chosen_move)
        )
        if not ok_fm:
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=False, action=act, slot=parsed_slot, move=chosen_move, state=state, error=err,
            )

        if chosen_move == "FLY":
            return self._finish_fly(parsed_slot, fly_destination, state)

        softboiled_transferred = False
        last_text: str | None = None
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, move=chosen_move,
                    state=state, error="stopped", screen_text_override=last_text,
                )
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, move=chosen_move,
                    state=state, error="interrupted by battle", screen_text_override=last_text,
                )
            screen_text = status.get("screen_text")
            if isinstance(screen_text, str) and screen_text.strip():
                last_text = screen_text
            norm_text = normalize_screen_text(screen_text)
            if norm_text and _FIELD_MOVE_REJECT_RE.search(norm_text):
                reject_text = str(screen_text)
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, move=chosen_move,
                    state=state, error=reject_text, screen_text_override=reject_text,
                )
            menu = _menu_dict(status)
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                return self._party_action_result(
                    ok=True, action=act, slot=parsed_slot, second_slot=parsed_second,
                    move=chosen_move, state=state, screen_text_override=last_text,
                )
            if _is_party_roster_menu(menu):
                if chosen_move == "SOFTBOILED" and not softboiled_transferred:
                    if parsed_second is None:
                        state = self._back_out_to_overworld()
                        return self._party_action_result(
                            ok=False, action=act, slot=parsed_slot, move=chosen_move,
                            state=state, error="second_slot is required for SOFTBOILED",
                            screen_text_override=last_text,
                        )
                    ok_rec, state, err = self._move_party_cursor(parsed_second - 1)
                    if not ok_rec:
                        state = self._back_out_to_overworld()
                        return self._party_action_result(
                            ok=False, action=act, slot=parsed_slot, second_slot=parsed_second,
                            move=chosen_move, state=state, error=err,
                            screen_text_override=last_text,
                        )
                    softboiled_transferred = True
                    state = self._press_menu("A")
                    continue
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=True, action=act, slot=parsed_slot, second_slot=parsed_second,
                    move=chosen_move, state=state, screen_text_override=last_text,
                )
            if menu is not None and menu.get("kind") == "start":
                state = self._back_out_to_overworld()
                return self._party_action_result(
                    ok=True, action=act, slot=parsed_slot, second_slot=parsed_second,
                    move=chosen_move, state=state, screen_text_override=last_text,
                )
            if self._is_yes_no(status, pokemon):
                return self._party_action_result(
                    ok=False, action=act, slot=parsed_slot, move=chosen_move,
                    state=state, error="unexpected yes_no prompt during field move",
                    screen_text_override=last_text,
                )
            state = self._press_menu("A")

        return self._party_action_result(
            ok=False, action=act, slot=parsed_slot, move=chosen_move,
            state=state, error=f"field move {chosen_move} did not settle within poll limit",
            screen_text_override=last_text,
        )

    def _finish_fly(
        self, slot: int, fly_destination: str | None, state: dict[str, Any]
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        screen_text = status.get("screen_text")
        norm_text = normalize_screen_text(screen_text)
        if norm_text and _FIELD_MOVE_REJECT_RE.search(norm_text):
            reject_text = str(screen_text)
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=False, action="field_move", slot=slot, move="FLY",
                state=state, error=reject_text, screen_text_override=reject_text,
            )
        target_clean = fly_destination.strip() if isinstance(fly_destination, str) else ""
        menu = _menu_dict(status)
        if not target_clean:
            selected_town = str(menu.get("selected") or "").strip() if menu else ""
            town_text = (
                selected_town
                or (str(screen_text) if isinstance(screen_text, str) and screen_text.strip() else None)
            )
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=False, action="field_move", slot=slot, move="FLY",
                state=state, error="fly_destination is required when using FLY",
                screen_text_override=town_text,
            )
        wanted = normalize_item_name(target_clean)
        matched = False
        last_label: str | None = (
            str(menu.get("selected") or "").strip()
            if menu and menu.get("selected")
            else (str(screen_text) if isinstance(screen_text, str) else None)
        )
        for _ in range(MAX_FLY_STEPS):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return self._party_action_result(
                    ok=False, action="field_move", slot=slot, move="FLY",
                    state=state, error="interrupted by battle",
                )
            menu = _menu_dict(status)
            raw_text = status.get("screen_text")
            selected = str(menu.get("selected") or "").strip() if menu else ""
            if selected:
                last_label = selected
            elif isinstance(raw_text, str) and raw_text.strip():
                last_label = raw_text
            candidates = [
                normalize_item_name(selected),
                normalize_item_name(str(raw_text or "")),
            ]
            if any(wanted and wanted in cand for cand in candidates if cand):
                matched = True
                break
            state = self._press_menu("DOWN", frames=MENU_CURSOR_FRAMES)

        if not matched:
            state = self._back_out_to_overworld()
            return self._party_action_result(
                ok=False, action="field_move", slot=slot, move="FLY",
                state=state, error=f"fly destination '{target_clean}' not found on Town Map",
                screen_text_override=last_label,
            )

        state = self._press_menu("A")
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _control_mode(status, pokemon) == "OVERWORLD" and _menu_dict(status) is None:
                return self._party_action_result(
                    ok=True, action="field_move", slot=slot, move="FLY",
                    state=state, screen_text_override=last_label,
                )
            state = self._press_menu("A")
        return self._party_action_result(
            ok=False, action="field_move", slot=slot, move="FLY",
            state=state, error="FLY did not settle to overworld",
            screen_text_override=last_label,
        )

    @staticmethod
    def _parse_mart_entry(label: str) -> tuple[str, int | None]:
        match = _MART_PRICE_RE.match(label.strip())
        if match is None:
            return label.strip(), None
        name = match.group(1).strip()
        price = int(match.group(2).replace(",", ""))
        return name, price

    def _back_out_mart_to_top(self, max_presses: int = 6) -> dict[str, Any]:
        state = self._poll_state()
        for _ in range(max_presses):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                break
            menu = _menu_dict(status)
            if _is_mart_top_menu(menu):
                break
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                break
            state = self._press_menu("B")
        return state

    def _reach_mart_menu(
        self, desired_sub: str | None = None
    ) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        pressed_overworld_a = False
        for _ in range(MAX_CLERK_GREETING_POLLS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if _is_mart_top_menu(menu):
                return True, state, None
            if (
                desired_sub == "buy"
                and _is_mart_buy_list(menu)
                and _menu_scroll(menu, pokemon) == 0
                and _menu_cursor(menu, pokemon) == 0
            ):
                return True, state, None
            if menu is not None and menu.get("kind") == "quantity":
                state = self._press_menu("B")
                continue
            if _is_mart_buy_list(menu) or _is_bag_scroll_list(menu):
                state = self._press_menu("B")
                continue
            if self._is_yes_no(status, pokemon):
                return False, state, "unexpected yes_no prompt while opening Mart menu"
            if menu is not None and menu.get("kind") not in {"mart", "menu"}:
                return False, state, f"unexpected '{menu.get('kind')}' menu while opening Mart"
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                if pressed_overworld_a:
                    return False, state, "no Mart menu opened — face a Mart clerk first"
                pressed_overworld_a = True
            state = self._press_menu("A")
        return False, state, "Mart menu did not open"

    def _wait_for_mart_buy_list(
        self, state: dict[str, Any], *, max_polls: int = 8
    ) -> dict[str, Any]:
        for _ in range(max_polls):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                break
            menu = _menu_dict(status)
            if _is_mart_buy_list(menu):
                break
            if _is_mart_top_menu(menu):
                break
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                break
            self._env.sequence([{"type": "wait", "frames": MENU_CURSOR_FRAMES}])
            state = self._poll_state()
        return state

    def _adjust_quantity_picker(
        self, target_qty: int
    ) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        for _ in range(MAX_QUANTITY_STEPS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if menu is None or menu.get("kind") != "quantity":
                return False, state, "quantity picker closed unexpectedly"
            cur_qty = menu.get("quantity")
            if not isinstance(cur_qty, int):
                return False, state, "quantity picker missing numeric quantity"
            if cur_qty == target_qty:
                return True, state, None
            button = "UP" if cur_qty < target_qty else "DOWN"
            state = self._press_menu(button, frames=MENU_CURSOR_FRAMES)
        return False, state, f"could not set quantity to {target_qty}"

    def _shop_result(
        self,
        *,
        ok: bool,
        action: str,
        state: Mapping[str, Any],
        item: str | None = None,
        quantity: int | None = None,
        stock: list[dict[str, Any]] | None = None,
        money_before: Any = None,
        money_after: Any = None,
        bag_qty_before: int | None = None,
        bag_qty_after: int | None = None,
        error: str | None = None,
        screen_text_override: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        result: dict[str, Any] = {
            "ok": ok,
            "action": action,
            "screen_text": screen_text_override if screen_text_override is not None else status.get("screen_text"),
        }
        if stock is not None:
            result["stock"] = stock
        if item is not None:
            result["item"] = item
        if quantity is not None:
            result["quantity"] = quantity
        if money_before is not None or money_after is not None:
            result["money_before"] = money_before
            result["money_after"] = money_after
        if bag_qty_before is not None or bag_qty_after is not None:
            result["bag_qty_before"] = bag_qty_before
            result["bag_qty_after"] = bag_qty_after
        if error is not None:
            result["error"] = error
        return result

    def tool_shop(
        self, action: str, item_name: str | None = None, quantity: int = 1
    ) -> dict[str, Any]:
        state = self._poll_state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        act = action.strip().lower() if isinstance(action, str) else ""
        cleaned_item = item_name.strip() if isinstance(item_name, str) else ""

        if not gen1_rom_loaded(state):
            return self._shop_result(ok=False, action=act, state=state, error="shop requires a Gen 1 ROM")
        if _is_in_battle(status, pokemon):
            return self._shop_result(ok=False, action=act, state=state, error="cannot shop during battle")
        if act not in {"list", "buy", "sell"}:
            return self._shop_result(
                ok=False, action=act, state=state, error="action must be 'list', 'buy', or 'sell'"
            )

        parsed_qty = _parse_int_arg(quantity)
        if parsed_qty is None or parsed_qty < 1 or parsed_qty > 99:
            return self._shop_result(
                ok=False, action=act, state=state, item=cleaned_item or None,
                error="quantity must be an integer between 1 and 99",
            )
        if act in {"buy", "sell"} and not cleaned_item:
            return self._shop_result(
                ok=False, action=act, state=state, error=f"item_name is required for shop action '{act}'"
            )

        sell_bag_slot: int | None = None
        sell_canonical: str = cleaned_item
        sell_item_id: Any = None
        bag_qty_before = 0
        if act == "sell":
            raw_bag = status.get("bag")
            bag: list[Any] = raw_bag if isinstance(raw_bag, list) else []
            found = find_overworld_bag_item(bag, cleaned_item)
            if found is None:
                return self._shop_result(
                    ok=False, action=act, state=state, item=cleaned_item, quantity=parsed_qty,
                    error=f"item '{cleaned_item}' not in bag",
                )
            sell_bag_slot, entry = found
            sell_canonical = str(entry.get("name") or cleaned_item)
            sell_item_id = entry.get("id")
            bag_qty_before = int(entry.get("quantity") or 0)
            if bag_qty_before < parsed_qty:
                return self._shop_result(
                    ok=False, action=act, state=state, item=sell_canonical, quantity=parsed_qty,
                    bag_qty_before=bag_qty_before, bag_qty_after=bag_qty_before,
                    error=f"only have {bag_qty_before}x {sell_canonical} in bag (requested {parsed_qty})",
                )

        money_before = status.get("money")
        ok_mart, state, err = self._reach_mart_menu("buy" if act in {"list", "buy"} else None)
        if not ok_mart:
            return self._shop_result(
                ok=False, action=act, state=state, item=cleaned_item or None,
                error=err,
            )

        if act == "list":
            if _is_mart_top_menu(_menu_dict(state.get("status") or {})):
                ok_buy, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "BUY")
                if not ok_buy:
                    state = self._back_out_mart_to_top()
                    return self._shop_result(ok=False, action=act, state=state, error=err)
                state = self._wait_for_mart_buy_list(state)
                if not _is_mart_buy_list(_menu_dict(state.get("status") or {})):
                    state = self._back_out_mart_to_top()
                    return self._shop_result(
                        ok=False, action=act, state=state, error="Mart BUY list did not open"
                    )

            stock_by_idx: dict[int, dict[str, Any]] = {}
            stalled = 0
            last_pos: tuple[int, int] | None = None
            for _ in range(MAX_LIST_SCROLL_STEPS):
                if self._env.should_stop():
                    break
                status = state.get("status") or {}
                pokemon = state.get("pokemon") or {}
                if _is_in_battle(status, pokemon):
                    return self._shop_result(ok=False, action=act, state=state, error="interrupted by battle")
                menu = _menu_dict(status)
                if not _is_mart_buy_list(menu):
                    break
                items = _menu_items(menu)
                scroll = _menu_scroll(menu, pokemon)
                cursor = _menu_cursor(menu, pokemon)
                saw_cancel = False
                for row, label in enumerate(items):
                    if label.upper() == "CANCEL":
                        saw_cancel = True
                        continue
                    name, price = self._parse_mart_entry(label)
                    stock_by_idx[scroll + row] = {"name": name, "price": price}
                if saw_cancel:
                    break
                pos = (scroll, cursor)
                if pos == last_pos:
                    stalled += 1
                    if stalled >= 2:
                        break
                else:
                    stalled = 0
                last_pos = pos
                state = self._press_menu("DOWN", frames=MENU_CURSOR_FRAMES)

            stock = [stock_by_idx[idx] for idx in sorted(stock_by_idx)]
            state = self._back_out_mart_to_top()
            return self._shop_result(ok=True, action=act, state=state, stock=stock)

        if act == "buy":
            if _is_mart_top_menu(_menu_dict(state.get("status") or {})):
                ok_buy, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "BUY")
                if not ok_buy:
                    state = self._back_out_mart_to_top()
                    return self._shop_result(ok=False, action=act, state=state, item=cleaned_item, quantity=parsed_qty, error=err)
                state = self._wait_for_mart_buy_list(state)
                if not _is_mart_buy_list(_menu_dict(state.get("status") or {})):
                    state = self._back_out_mart_to_top()
                    return self._shop_result(
                        ok=False, action=act, state=state, item=cleaned_item, quantity=parsed_qty,
                        money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                        error="Mart BUY list did not open",
                    )

            matched_name: str | None = None
            unit_price: int | None = None
            stalled = 0
            last_pos = None
            for _ in range(MAX_LIST_SCROLL_STEPS):
                if self._env.should_stop():
                    break
                status = state.get("status") or {}
                pokemon = state.get("pokemon") or {}
                if _is_in_battle(status, pokemon):
                    return self._shop_result(ok=False, action=act, state=state, item=cleaned_item, quantity=parsed_qty, error="interrupted by battle")
                menu = _menu_dict(status)
                if not _is_mart_buy_list(menu):
                    break
                items = _menu_items(menu)
                scroll = _menu_scroll(menu, pokemon)
                cursor = _menu_cursor(menu, pokemon)
                selected = str(menu.get("selected") or "").strip() if menu else ""
                sel_name, sel_price = self._parse_mart_entry(selected)
                if selected and item_names_match(sel_name, cleaned_item):
                    matched_name = sel_name
                    unit_price = sel_price
                    break
                vis_idx = next(
                    (
                        i
                        for i, label in enumerate(items)
                        if label.upper() != "CANCEL"
                        and item_names_match(self._parse_mart_entry(label)[0], cleaned_item)
                    ),
                    None,
                )
                if vis_idx is not None:
                    state = self._press_menu("DOWN" if cursor < vis_idx else "UP", frames=MENU_CURSOR_FRAMES)
                    continue
                if selected.upper() == "CANCEL":
                    break
                pos = (scroll, cursor)
                if pos == last_pos:
                    stalled += 1
                    if stalled >= 2:
                        break
                else:
                    stalled = 0
                last_pos = pos
                state = self._press_menu("DOWN", frames=MENU_CURSOR_FRAMES)

            if matched_name is None:
                state = self._back_out_mart_to_top()
                return self._shop_result(
                    ok=False, action=act, state=state, item=cleaned_item, quantity=parsed_qty,
                    money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                    error=f"item '{cleaned_item}' not found in Mart stock",
                )

            buy_qty_before = bag_item_quantity(state.get("status") or {}, matched_name)
            state = self._press_menu("A")
            status = state.get("status") or {}
            norm_text = normalize_screen_text(status.get("screen_text"))
            if norm_text and (_MART_NO_MONEY_RE.search(norm_text) or _MART_BAG_FULL_RE.search(norm_text)):
                err_text = str(status.get("screen_text"))
                state = self._back_out_mart_to_top()
                return self._shop_result(
                    ok=False, action=act, state=state, item=matched_name, quantity=parsed_qty,
                    money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                    bag_qty_before=buy_qty_before,
                    bag_qty_after=bag_item_quantity(state.get("status") or {}, matched_name),
                    error=err_text, screen_text_override=err_text,
                )

            menu = _menu_dict(status)
            if menu is not None and menu.get("kind") == "quantity":
                if unit_price is None and isinstance(menu.get("price"), int) and isinstance(menu.get("quantity"), int) and menu["quantity"] > 0:
                    unit_price = menu["price"] // menu["quantity"]
                if isinstance(money_before, int) and isinstance(unit_price, int) and unit_price * parsed_qty > money_before:
                    state = self._press_menu("B")
                    state = self._back_out_mart_to_top()
                    return self._shop_result(
                        ok=False, action=act, state=state, item=matched_name, quantity=parsed_qty,
                        money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                        bag_qty_before=buy_qty_before,
                        bag_qty_after=bag_item_quantity(state.get("status") or {}, matched_name),
                        error=f"not enough money ({money_before} < {unit_price * parsed_qty} for {parsed_qty}x {matched_name})",
                    )
                ok_qty, state, err = self._adjust_quantity_picker(parsed_qty)
                if not ok_qty:
                    state = self._back_out_mart_to_top()
                    return self._shop_result(
                        ok=False, action=act, state=state, item=matched_name, quantity=parsed_qty,
                        money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                        bag_qty_before=buy_qty_before,
                        bag_qty_after=bag_item_quantity(state.get("status") or {}, matched_name),
                        error=err,
                    )
                state = self._press_menu("A")

            return self._finish_shop_transaction(
                act="buy",
                item_name=matched_name,
                item_id=None,
                quantity=parsed_qty,
                money_before=money_before,
                bag_qty_before=buy_qty_before,
                state=state,
            )

        assert sell_bag_slot is not None
        ok_sell, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "SELL")
        if not ok_sell:
            state = self._back_out_mart_to_top()
            return self._shop_result(
                ok=False, action=act, state=state, item=sell_canonical, quantity=parsed_qty,
                money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(state.get("status") or {}, sell_canonical, sell_item_id),
                error=err,
            )
        ok_scroll, state, err = self._scroll_bag_and_select(sell_canonical, sell_bag_slot)
        if not ok_scroll:
            state = self._back_out_mart_to_top()
            return self._shop_result(
                ok=False, action=act, state=state, item=sell_canonical, quantity=parsed_qty,
                money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(state.get("status") or {}, sell_canonical, sell_item_id),
                error=err,
            )
        status = state.get("status") or {}
        norm_text = normalize_screen_text(status.get("screen_text"))
        if norm_text and _MART_CANT_SELL_RE.search(norm_text):
            err_text = str(status.get("screen_text"))
            state = self._back_out_mart_to_top()
            return self._shop_result(
                ok=False, action=act, state=state, item=sell_canonical, quantity=parsed_qty,
                money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(state.get("status") or {}, sell_canonical, sell_item_id),
                error=err_text, screen_text_override=err_text,
            )
        menu = _menu_dict(status)
        if menu is not None and menu.get("kind") == "quantity":
            ok_qty, state, err = self._adjust_quantity_picker(parsed_qty)
            if not ok_qty:
                state = self._back_out_mart_to_top()
                return self._shop_result(
                    ok=False, action=act, state=state, item=sell_canonical, quantity=parsed_qty,
                    money_before=money_before, money_after=(state.get("status") or {}).get("money"),
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(state.get("status") or {}, sell_canonical, sell_item_id),
                    error=err,
                )
            state = self._press_menu("A")

        return self._finish_shop_transaction(
            act="sell",
            item_name=sell_canonical,
            item_id=sell_item_id,
            quantity=parsed_qty,
            money_before=money_before,
            bag_qty_before=bag_qty_before,
            state=state,
        )

    def _settle_shop_text(self, state: dict[str, Any]) -> dict[str, Any]:
        def _is_settled(cur_state: Mapping[str, Any]) -> bool:
            status = cur_state.get("status") or {}
            pokemon = cur_state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return True
            raw_text = status.get("screen_text")
            text = raw_text if isinstance(raw_text, str) else ""
            menu = _menu_dict(status)
            ctrl = _control_mode(status, pokemon)
            if ctrl == "OVERWORLD" and menu is None and not text.strip():
                return True
            if "▼" in text:
                return True
            if self._is_yes_no(status, pokemon):
                return True
            if not text.strip() and (
                _is_mart_buy_list(menu)
                or _is_bag_scroll_list(menu)
                or _is_mart_top_menu(menu)
            ):
                return True
            return False

        if self._env.should_stop() or _is_settled(state):
            return state

        status = state.get("status") or {}
        last_text = str(status.get("screen_text") or "")
        raw_frame = state.get("frame")
        prev_frame = (
            raw_frame
            if isinstance(raw_frame, int) and not isinstance(raw_frame, bool)
            else None
        )
        stable = 0
        no_frame_polls = 0
        for _ in range(SHOP_TEXT_SETTLE_MAX_POLLS):
            if self._env.should_stop():
                break
            self._env.sequence([{"type": "wait", "frames": SHOP_TEXT_SETTLE_STEP_FRAMES}])
            state = self._poll_state()
            if _is_settled(state):
                break
            cur_frame_raw = state.get("frame")
            cur_frame = (
                cur_frame_raw
                if isinstance(cur_frame_raw, int) and not isinstance(cur_frame_raw, bool)
                else None
            )
            if cur_frame is not None:
                if prev_frame is not None and cur_frame == prev_frame:
                    break
                prev_frame = cur_frame
                no_frame_polls = 0
            else:
                no_frame_polls += 1
            cur_status = state.get("status") or {}
            cur_text = str(cur_status.get("screen_text") or "")
            if cur_text == last_text:
                stable += 1
                if cur_text.strip() and stable >= 2:
                    break
                if cur_frame is None and no_frame_polls >= 2:
                    break
            else:
                stable = 0
                last_text = cur_text
        return state

    def _finish_shop_transaction(
        self,
        *,
        act: str,
        item_name: str,
        item_id: Any,
        quantity: int,
        money_before: Any,
        bag_qty_before: int,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        confirmed = False
        last_text: str | None = None
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return self._shop_result(
                    ok=False, action=act, state=state, item=item_name, quantity=quantity,
                    money_before=money_before, money_after=status.get("money"),
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(status, item_name, item_id),
                    error="interrupted by battle", screen_text_override=last_text,
                )
            raw_text = status.get("screen_text")
            if isinstance(raw_text, str) and raw_text.strip():
                last_text = raw_text
            norm_text = normalize_screen_text(raw_text)
            if norm_text and (
                _MART_NO_MONEY_RE.search(norm_text)
                or _MART_BAG_FULL_RE.search(norm_text)
                or _MART_CANT_SELL_RE.search(norm_text)
            ):
                err_text = str(raw_text)
                state = self._back_out_mart_to_top()
                st = state.get("status") or {}
                return self._shop_result(
                    ok=False, action=act, state=state, item=item_name, quantity=quantity,
                    money_before=money_before, money_after=st.get("money"),
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(st, item_name, item_id),
                    error=err_text, screen_text_override=err_text,
                )
            if self._is_yes_no(status, pokemon) and not confirmed:
                confirmed = True
                state = self._select_yes_no(yes=True)
                state = self._settle_shop_text(state)
                continue
            menu = _menu_dict(status)
            in_overworld = _control_mode(status, pokemon) == "OVERWORLD" and menu is None
            if confirmed and (
                _is_mart_buy_list(menu)
                or _is_bag_scroll_list(menu)
                or _is_mart_top_menu(menu)
                or self._is_yes_no(status, pokemon)
                or in_overworld
            ):
                state = self._settle_shop_text(state)
                status = state.get("status") or {}
                settled_text = status.get("screen_text")
                if isinstance(settled_text, str) and settled_text.strip():
                    last_text = settled_text
                return self._shop_result(
                    ok=True, action=act, state=state, item=item_name, quantity=quantity,
                    money_before=money_before, money_after=status.get("money"),
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(status, item_name, item_id),
                    screen_text_override=last_text,
                )
            if in_overworld:
                break
            state = self._press_menu("A")
            if confirmed:
                state = self._settle_shop_text(state)

        status = state.get("status") or {}
        return self._shop_result(
            ok=False, action=act, state=state, item=item_name, quantity=quantity,
            money_before=money_before, money_after=status.get("money"),
            bag_qty_before=bag_qty_before,
            bag_qty_after=bag_item_quantity(status, item_name, item_id),
            error=f"shop {act} transaction did not settle within poll limit",
            screen_text_override=last_text,
        )

    def _back_out_to_bills_pc(self, max_presses: int = 6) -> dict[str, Any]:
        state = self._poll_state()
        for _ in range(max_presses):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                break
            menu = _menu_dict(status)
            if _is_bills_pc_menu(menu):
                break
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                break
            state = self._press_menu("B")
        return state

    def _reach_bills_pc(self) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        pressed_overworld_a = False
        for _ in range(MAX_PC_OPEN_POLLS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if _is_bills_pc_menu(menu):
                return True, state, None
            if _is_pc_main_menu(menu):
                ok_sel, state, err = self._select_fixed_menu_entry(
                    lambda s: "SOMEONE'S PC" in s.upper() or "BILL'S PC" in s.upper()
                )
                if not ok_sel:
                    return False, state, err
                continue
            if _is_pc_box_list(menu):
                state = self._press_menu("B")
                continue
            if self._is_yes_no(status, pokemon):
                return False, state, "unexpected yes_no prompt while opening PC"
            if menu is not None and menu.get("kind") not in {"pc", "menu"}:
                return False, state, f"unexpected '{menu.get('kind')}' menu while opening PC"
            if _control_mode(status, pokemon) == "OVERWORLD" and menu is None:
                if pressed_overworld_a:
                    return False, state, "no PC menu opened — face a PC first"
                pressed_overworld_a = True
            state = self._press_menu("A")
        return False, state, "Bill's PC menu did not open"

    def _scroll_pc_to_index(
        self, target_idx: int, *, match_box_num: int | None = None
    ) -> tuple[bool, dict[str, Any], str | None]:
        state = self._poll_state()
        stalled = 0
        last_pos: tuple[int, int] | None = None
        box_pattern = re.compile(rf"^BOX\s*#?\s*{match_box_num}$", re.IGNORECASE) if match_box_num is not None else None
        for _ in range(MAX_LIST_SCROLL_STEPS):
            if self._env.should_stop():
                return False, state, "stopped"
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            if _is_in_battle(status, pokemon):
                return False, state, "interrupted by battle"
            menu = _menu_dict(status)
            if menu is None:
                return False, state, "PC list closed unexpectedly"
            items = _menu_items(menu)
            scroll = _menu_scroll(menu, pokemon)
            cursor = _menu_cursor(menu, pokemon)
            selected = str(menu.get("selected") or "").strip()
            abs_idx = scroll + cursor
            if box_pattern is not None:
                if selected and box_pattern.match(selected):
                    return True, state, None
                vis_idx = next((i for i, label in enumerate(items) if box_pattern.match(label)), None)
                if vis_idx is not None:
                    state = self._press_menu("DOWN" if cursor < vis_idx else "UP", frames=MENU_CURSOR_FRAMES)
                    continue
            else:
                if abs_idx == target_idx:
                    if selected.upper() == "CANCEL":
                        return False, state, f"slot {target_idx + 1} is out of range for current PC box"
                    return True, state, None
                if selected.upper() == "CANCEL" and abs_idx <= target_idx:
                    return False, state, f"slot {target_idx + 1} is out of range for current PC box"
            pos = (scroll, cursor)
            if pos == last_pos:
                stalled += 1
                if stalled >= 2:
                    return False, state, f"could not reach slot {target_idx + 1} in PC list"
            else:
                stalled = 0
            last_pos = pos
            state = self._press_menu("DOWN" if abs_idx < target_idx else "UP", frames=MENU_CURSOR_FRAMES)
        return False, state, f"could not reach slot {target_idx + 1} in PC list"

    def _pc_result(
        self,
        *,
        ok: bool,
        action: str,
        state: Mapping[str, Any],
        slot: int | None = None,
        box: int | None = None,
        pokemon_list: list[str] | None = None,
        empty: bool | None = None,
        party_count_before: int | None = None,
        party_count_after: int | None = None,
        error: str | None = None,
        screen_text_override: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        result: dict[str, Any] = {
            "ok": ok,
            "action": action,
            "screen_text": screen_text_override if screen_text_override is not None else status.get("screen_text"),
        }
        if slot is not None:
            result["slot"] = slot
        if box is not None:
            result["box"] = box
        if pokemon_list is not None:
            result["pokemon"] = pokemon_list
        if empty is not None:
            result["empty"] = empty
        if party_count_before is not None or party_count_after is not None:
            result["party_count_before"] = party_count_before
            result["party_count_after"] = party_count_after
        if error is not None:
            result["error"] = error
        return result

    def tool_pc_pokemon(
        self,
        action: str,
        slot: int | None = None,
        box: int | None = None,
    ) -> dict[str, Any]:
        state = self._poll_state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        act = action.strip().lower() if isinstance(action, str) else ""

        if not gen1_rom_loaded(state):
            return self._pc_result(ok=False, action=act, state=state, error="pc_pokemon requires a Gen 1 ROM")
        if _is_in_battle(status, pokemon):
            return self._pc_result(ok=False, action=act, state=state, error="cannot use PC during battle")
        if act not in {"list", "withdraw", "deposit", "change_box"}:
            return self._pc_result(
                ok=False, action=act, state=state,
                error="action must be 'list', 'withdraw', 'deposit', or 'change_box'",
            )

        party_count_before = len(real_party(status))
        parsed_slot: int | None = None
        parsed_box: int | None = None
        if act == "withdraw":
            parsed_slot = _parse_int_arg(slot)
            if parsed_slot is None or parsed_slot < 1:
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before, party_count_after=party_count_before,
                    error="withdraw requires slot >= 1",
                )
            if party_count_before >= 6:
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before, party_count_after=party_count_before,
                    error="party is full (6/6) — deposit a Pokemon first",
                )
        elif act == "deposit":
            parsed_slot = _parse_int_arg(slot)
            if party_count_before <= 1:
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before, party_count_after=party_count_before,
                    error="cannot deposit your last Pokemon",
                )
            if parsed_slot is None or parsed_slot < 1 or parsed_slot > party_count_before:
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before, party_count_after=party_count_before,
                    error=f"invalid deposit slot {slot} (party has {party_count_before} Pokemon)",
                )
        elif act == "change_box":
            parsed_box = _parse_int_arg(box)
            if parsed_box is None or parsed_box < 1 or parsed_box > MAX_PC_BOX_NUM:
                return self._pc_result(
                    ok=False, action=act, state=state, box=parsed_box,
                    error=f"box must be an integer between 1 and {MAX_PC_BOX_NUM}",
                )

        ok_pc, state, err = self._reach_bills_pc()
        if not ok_pc:
            return self._pc_result(
                ok=False, action=act, state=state, slot=parsed_slot, box=parsed_box,
                party_count_before=party_count_before if act in {"withdraw", "deposit"} else None,
                party_count_after=len(real_party(state.get("status") or {})) if act in {"withdraw", "deposit"} else None,
                error=err,
            )

        if act == "list":
            ok_sel, state, err = self._select_fixed_menu_entry(lambda s: "WITHDRAW" in s.upper())
            if not ok_sel:
                state = self._back_out_to_bills_pc()
                return self._pc_result(ok=False, action=act, state=state, error=err)

            status = state.get("status") or {}
            norm_text = normalize_screen_text(status.get("screen_text"))
            menu = _menu_dict(status)
            items = _menu_items(menu)
            if (norm_text and _PC_EMPTY_RE.search(norm_text)) or (
                _is_pc_box_list(menu) and (not items or [i.upper() for i in items] == ["CANCEL"])
            ):
                empty_text = status.get("screen_text")
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=True, action=act, state=state, pokemon_list=[], empty=True,
                    screen_text_override=str(empty_text) if isinstance(empty_text, str) else None,
                )

            rows_by_idx: dict[int, str] = {}
            stalled = 0
            last_pos: tuple[int, int] | None = None
            for _ in range(MAX_LIST_SCROLL_STEPS):
                if self._env.should_stop():
                    break
                status = state.get("status") or {}
                pokemon = state.get("pokemon") or {}
                if _is_in_battle(status, pokemon):
                    return self._pc_result(ok=False, action=act, state=state, error="interrupted by battle")
                menu = _menu_dict(status)
                if not _is_pc_box_list(menu):
                    break
                items = _menu_items(menu)
                scroll = _menu_scroll(menu, pokemon)
                cursor = _menu_cursor(menu, pokemon)
                saw_cancel = False
                for row, label in enumerate(items):
                    upper = label.upper()
                    if upper == "CANCEL":
                        saw_cancel = True
                        continue
                    if upper in _PC_TOP_CMDS:
                        continue
                    rows_by_idx[scroll + row] = label
                if saw_cancel:
                    break
                pos = (scroll, cursor)
                if pos == last_pos:
                    stalled += 1
                    if stalled >= 2:
                        break
                else:
                    stalled = 0
                last_pos = pos
                state = self._press_menu("DOWN", frames=MENU_CURSOR_FRAMES)

            ordered = [rows_by_idx[idx] for idx in sorted(rows_by_idx)]
            state = self._back_out_to_bills_pc()
            return self._pc_result(
                ok=True, action=act, state=state, pokemon_list=ordered, empty=len(ordered) == 0,
            )

        if act == "withdraw":
            assert parsed_slot is not None
            ok_sel, state, err = self._select_fixed_menu_entry(lambda s: "WITHDRAW" in s.upper())
            if not ok_sel:
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error=err,
                )
            status = state.get("status") or {}
            norm_text = normalize_screen_text(status.get("screen_text"))
            menu = _menu_dict(status)
            items = _menu_items(menu)
            if (norm_text and _PC_EMPTY_RE.search(norm_text)) or (
                _is_pc_box_list(menu) and (not items or [i.upper() for i in items] == ["CANCEL"])
            ):
                empty_text = status.get("screen_text")
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error="PC box is empty",
                    screen_text_override=str(empty_text) if isinstance(empty_text, str) else None,
                )

            ok_idx, state, err = self._scroll_pc_to_index(parsed_slot - 1)
            if not ok_idx:
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error=err,
                )
            state = self._press_menu("A")
            menu = _menu_dict(state.get("status") or {})
            if menu is not None and any(i.upper() == "WITHDRAW" for i in _menu_items(menu)):
                ok_sub, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "WITHDRAW")
                if not ok_sub:
                    state = self._back_out_to_bills_pc()
                    return self._pc_result(
                        ok=False, action=act, state=state, slot=parsed_slot,
                        party_count_before=party_count_before,
                        party_count_after=len(real_party(state.get("status") or {})),
                        error=err,
                    )

            last_text: str | None = None
            for _ in range(MAX_TEXT_ADVANCE_POLLS):
                if self._env.should_stop():
                    break
                status = state.get("status") or {}
                pokemon = state.get("pokemon") or {}
                raw_text = status.get("screen_text")
                if isinstance(raw_text, str) and raw_text.strip():
                    last_text = raw_text
                menu = _menu_dict(status)
                if _is_bills_pc_menu(menu) or _is_pc_box_list(menu) or (
                    _control_mode(status, pokemon) == "OVERWORLD" and menu is None
                ):
                    return self._pc_result(
                        ok=True, action=act, state=state, slot=parsed_slot,
                        party_count_before=party_count_before,
                        party_count_after=len(real_party(status)),
                        screen_text_override=last_text,
                    )
                state = self._press_menu("A")

            return self._pc_result(
                ok=False, action=act, state=state, slot=parsed_slot,
                party_count_before=party_count_before,
                party_count_after=len(real_party(state.get("status") or {})),
                error="withdraw did not settle within poll limit",
                screen_text_override=last_text,
            )

        if act == "deposit":
            assert parsed_slot is not None
            ok_sel, state, err = self._select_fixed_menu_entry(lambda s: "DEPOSIT" in s.upper())
            if not ok_sel:
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error=err,
                )
            status = state.get("status") or {}
            raw_box_text = status.get("screen_text")
            norm_box_text = normalize_screen_text(raw_box_text)
            if norm_box_text and _PC_BOX_FULL_RE.search(norm_box_text):
                err_text = str(raw_box_text)
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error=err_text, screen_text_override=err_text,
                )
            menu = _menu_dict(status)
            if _is_party_roster_menu(menu):
                ok_idx, state, err = self._move_party_cursor(parsed_slot - 1)
            else:
                ok_idx, state, err = self._scroll_pc_to_index(parsed_slot - 1)
            if not ok_idx:
                state = self._back_out_to_bills_pc()
                return self._pc_result(
                    ok=False, action=act, state=state, slot=parsed_slot,
                    party_count_before=party_count_before,
                    party_count_after=len(real_party(state.get("status") or {})),
                    error=err,
                )
            state = self._press_menu("A")
            menu = _menu_dict(state.get("status") or {})
            if menu is not None and any(i.upper() == "DEPOSIT" for i in _menu_items(menu)):
                ok_sub, state, err = self._select_fixed_menu_entry(lambda s: s.upper() == "DEPOSIT")
                if not ok_sub:
                    state = self._back_out_to_bills_pc()
                    return self._pc_result(
                        ok=False, action=act, state=state, slot=parsed_slot,
                        party_count_before=party_count_before,
                        party_count_after=len(real_party(state.get("status") or {})),
                        error=err,
                    )

            last_text = None
            for _ in range(MAX_TEXT_ADVANCE_POLLS):
                if self._env.should_stop():
                    break
                status = state.get("status") or {}
                pokemon = state.get("pokemon") or {}
                raw_text = status.get("screen_text")
                if isinstance(raw_text, str) and raw_text.strip():
                    last_text = raw_text
                norm_text = normalize_screen_text(raw_text)
                if norm_text and _PC_BOX_FULL_RE.search(norm_text):
                    err_text = str(raw_text)
                    state = self._back_out_to_bills_pc()
                    return self._pc_result(
                        ok=False, action=act, state=state, slot=parsed_slot,
                        party_count_before=party_count_before,
                        party_count_after=len(real_party(state.get("status") or {})),
                        error=err_text, screen_text_override=err_text,
                    )
                menu = _menu_dict(status)
                if _is_bills_pc_menu(menu) or _is_pc_box_list(menu) or _is_party_roster_menu(menu) or (
                    _control_mode(status, pokemon) == "OVERWORLD" and menu is None
                ):
                    return self._pc_result(
                        ok=True, action=act, state=state, slot=parsed_slot,
                        party_count_before=party_count_before,
                        party_count_after=len(real_party(status)),
                        screen_text_override=last_text,
                    )
                state = self._press_menu("A")

            return self._pc_result(
                ok=False, action=act, state=state, slot=parsed_slot,
                party_count_before=party_count_before,
                party_count_after=len(real_party(state.get("status") or {})),
                error="deposit did not settle within poll limit",
                screen_text_override=last_text,
            )

        assert parsed_box is not None
        ok_sel, state, err = self._select_fixed_menu_entry(lambda s: "CHANGE BOX" in s.upper())
        if not ok_sel:
            state = self._back_out_to_bills_pc()
            return self._pc_result(ok=False, action=act, state=state, box=parsed_box, error=err)

        box_list_open = False
        last_text = None
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            raw_text = status.get("screen_text")
            if isinstance(raw_text, str) and raw_text.strip():
                last_text = raw_text
            menu = _menu_dict(status)
            items = _menu_items(menu)
            if menu is not None and any(re.match(r"^BOX\s*#?\s*\d+$", i, re.IGNORECASE) for i in items):
                box_list_open = True
                break
            if self._is_yes_no(status, pokemon):
                norm_text = normalize_screen_text(raw_text)
                if not norm_text or _PC_SAVE_PROMPT_RE.search(norm_text):
                    state = self._select_yes_no(yes=True)
                    continue
                return self._pc_result(
                    ok=False, action=act, state=state, box=parsed_box,
                    error="unexpected yes_no prompt during change_box",
                    screen_text_override=last_text,
                )
            if _is_bills_pc_menu(menu):
                return self._pc_result(
                    ok=False, action=act, state=state, box=parsed_box,
                    error="change_box returned to PC menu before box list opened",
                    screen_text_override=last_text,
                )
            state = self._press_menu("A")

        if not box_list_open:
            state = self._back_out_to_bills_pc()
            return self._pc_result(
                ok=False, action=act, state=state, box=parsed_box,
                error="PC box list did not open", screen_text_override=last_text,
            )

        ok_box, state, err = self._scroll_pc_to_index(parsed_box - 1, match_box_num=parsed_box)
        if not ok_box:
            state = self._back_out_to_bills_pc()
            return self._pc_result(ok=False, action=act, state=state, box=parsed_box, error=err)

        state = self._press_menu("A")
        for _ in range(MAX_TEXT_ADVANCE_POLLS):
            if self._env.should_stop():
                break
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            raw_text = status.get("screen_text")
            if isinstance(raw_text, str) and raw_text.strip():
                last_text = raw_text
            if self._is_yes_no(status, pokemon):
                norm_text = normalize_screen_text(raw_text)
                if not norm_text or _PC_SAVE_PROMPT_RE.search(norm_text):
                    state = self._select_yes_no(yes=True)
                    continue
                return self._pc_result(
                    ok=False, action=act, state=state, box=parsed_box,
                    error="unexpected yes_no prompt during change_box",
                    screen_text_override=last_text,
                )
            menu = _menu_dict(status)
            if _is_bills_pc_menu(menu) or (
                _control_mode(status, pokemon) == "OVERWORLD" and menu is None
            ):
                return self._pc_result(
                    ok=True, action=act, state=state, box=parsed_box,
                    screen_text_override=last_text,
                )
            state = self._press_menu("A")

        return self._pc_result(
            ok=False, action=act, state=state, box=parsed_box,
            error="change_box did not settle within poll limit",
            screen_text_override=last_text,
        )
