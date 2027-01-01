"""Gen 1 battle state machine, FIGHT menu driver, semantic switch/item, and flee controller."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.pokered_names import MOVE_NAMES
from harness.runtime.autoplay import (
    BIT_FONT_LOADED,
    WINDOW_HIDDEN_Y,
    YES_NO_MAX_MENU_ITEM,
    gen1_rom_loaded,
    label_int,
)

BATTLE_ACTION_MENU_Y = 0x0E
BATTLE_ACTION_MENU_LEFT_X = 0x09
BATTLE_ACTION_MENU_RIGHT_X = 0x0F
BATTLE_SAFARI_MENU_LEFT_X = 0x01
BATTLE_SAFARI_MENU_RIGHT_X = 0x0D
BATTLE_MOVE_MENU_Y = 0x0C
BATTLE_MOVE_MENU_X = 0x05
BATTLE_PARTY_MENU_Y = 0x01
BATTLE_PARTY_MENU_X = 0x00
BATTLE_ITEM_MENU_Y = 0x04
BATTLE_ITEM_MENU_X = 0x05
BATTLE_LEARN_MENU_Y = 0x07
BATTLE_LEARN_MENU_X = 0x05
BATTLE_FORGET_MENU_Y = 0x08
BATTLE_FORGET_MENU_X = 0x05

BIT_TRAINER_BATTLE = 1 << 3
TEXT_BOX_MESSAGE = 0x01
TEXT_BOX_TWO_OPTION = 0x14
PAD_A = 0x01
PAD_B = 0x02
TWO_OPTION_CHOSE_FIRST = 1
TWO_OPTION_CHOSE_SECOND = 2

BATTLE_MENU_SETTLE_FRAMES = 20
MAX_BATTLE_MENU_POLLS = 48
MAX_FIGHT_OPEN_STATIC_POLLS = 8
MAX_BATTLE_MOVE_CURSOR_STEPS = 8
MAX_BATTLE_MOVE_ATTEMPTS = 2
MAX_BATTLE_RESOLVE_POLLS = 32
MAX_BATTLE_PARTY_CURSOR_STEPS = 12
MAX_PARTY_CANCEL_B_PRESSES = 3
MAX_PARTY_CANCEL_SETTLE_POLLS = 16
MAX_PARTY_CANCEL_STATIC_POLLS = 8
MAX_PARTY_CANCEL_A_PRESSES = 4
MAX_BATTLE_ITEM_SCROLL_STEPS = 48
MAX_BATTLE_ITEM_CONFIRM_POLLS = 8
BATTLE_TEXT_SETTLE_STEP_FRAMES = 10
BATTLE_TEXT_SETTLE_MAX_POLLS = 25
RUN_TEXT_SETTLE_STEP_FRAMES = 10
MAX_RUN_TEXT_SETTLE_POLLS = 12
RUN_EXIT_DRAIN_STEP_FRAMES = 15
MAX_RUN_EXIT_DRAIN_POLLS = 20
MAX_RUN_DISMISS_PRESSES = 4
MAX_POST_KO_DISMISS_PRESSES = 8
POKE_BALL_ITEM_IDS = frozenset({0x01, 0x02, 0x03, 0x04, 0x08})
POKE_BALL_NORMALIZED_NAMES = frozenset(
    {"pokeball", "greatball", "ultraball", "masterball", "safariball"}
)
_BAG_QTY_SUFFIX_RE = re.compile(r"(?:\s*[×x]\s*\d+|\s*¥\s*[\d,]+)\s*$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ITEM_REJECT_RE = re.compile(
    r"(?i)(?:won't have any effect|can't use|cannot use|blocked the ball|isn't the time to use)"
)
_SWITCH_REJECT_RE = re.compile(
    r"(?i)(?:already out|no will to fight|can't switch)"
)
_CATCH_TEXT_RE = re.compile(r"(?i)(?:gotcha|was caught)")
_NICKNAME_PROMPT_RE = re.compile(r"(?i)(?:give\s+a\s*(?:nickname)?|nickname\s+to)")
_RUN_ESCAPED_TEXT_RE = re.compile(r"(?i)got\s+away\s+safely")
_RUN_FAILED_TEXT_RE = re.compile(
    r"(?i)(?:can't\s+escape|cannot\s+escape|no!\s+there's\s+no\s+running)"
)
_SWITCH_PROMPT_TEXT_RE = re.compile(
    r"(?i)(?:change\s+(?:#|pk|pok[eé])?mon|use\s+next\s+(?:#|pk|pok[eé])?mon|\bswitch\b)"
)
_LEVEL_UP_STAT_BOX_RE = re.compile(
    r"(?i)(?:\bATTACK\b.*\bDEFENSE\b|\bSPEED\b.*\bSPECIAL\b)"
)
_POST_KO_WAITING_TEXT_RE = re.compile(
    r"(?i)(?:critical\s+hit|fainted!|gained\s+\d+\s+exp|grew\s+to\s+level|defeated\s+|sent\s+out|\battack\b.*\bdefense\b|\bspeed\b.*\bspecial\b)"
)


def _normalize_screen_text(text: Any) -> str:
    if not isinstance(text, str) or not text:
        return ""
    return " ".join(text.replace("/", " ").split())
BATTLE_CHOICE_PHASES = frozenset({"faint_switch", "yes_no", "learn_move", "safari_menu"})
BATTLE_BACK_OUT_PHASES = frozenset({"party_menu", "item_menu"})
BATTLE_TRANSITIONAL_PHASES = frozenset(
    {
        "intro",
        "text",
        "resolving",
        "faint_switch",
        "party_menu",
        "item_menu",
        "yes_no",
        "learn_move",
        "safari_menu",
        "blackout",
    }
)
STRUGGLE_MOVE_ID = 165


def real_party(status: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    party = (status or {}).get("party") or []
    return [mon for mon in party if isinstance(mon, dict) and (mon.get("level") or 0) >= 1]


def party_all_fainted(status: Mapping[str, Any] | None) -> bool:
    party = real_party(status)
    return bool(party) and all((mon.get("hp") or 0) == 0 for mon in party)


def party_has_living(status: Mapping[str, Any] | None) -> bool:
    return any((mon.get("hp") or 0) > 0 for mon in real_party(status))


def party_fully_healed(party: list[dict[str, Any]]) -> bool:
    if not party:
        return False
    return all(
        isinstance(mon.get("hp"), int)
        and isinstance(mon.get("max_hp"), int)
        and mon["max_hp"] > 0
        and mon["hp"] == mon["max_hp"]
        for mon in party
    )


def money_halved(before: Any, after: Any) -> bool:
    return (
        isinstance(before, int)
        and isinstance(after, int)
        and before > 0
        and after == before // 2
    )


def blackout_after_battle(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    battle_wipe_seen: bool = False,
) -> bool:
    wiped = (
        battle_wipe_seen
        or party_all_fainted(before)
        or party_all_fainted(after)
    )
    money_is_halved = money_halved(before.get("money"), after.get("money"))
    map_changed = (
        before.get("map_id") != after.get("map_id") and after.get("map_id") is not None
    )
    if (
        wiped
        and party_has_living(after)
        and not money_is_halved
        and not map_changed
        and before.get("money") == after.get("money")
    ):
        return False
    if wiped or party_all_fainted(after):
        return True
    after_party = real_party(after)
    before_party = real_party(before)
    if money_is_halved and (map_changed or party_fully_healed(after_party)):
        return True
    before_money, after_money = before.get("money"), after.get("money")
    if (
        map_changed
        and party_fully_healed(after_party)
        and not party_fully_healed(before_party)
        and isinstance(before_money, int)
        and isinstance(after_money, int)
        and after_money < before_money
    ):
        return True
    return False


def battle_end_outcome(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    via_run: bool,
    last_enemy_hp: Any = None,
    run_confirmed: bool = False,
    battle_wipe_seen: bool = False,
) -> str:
    if after.get("battle"):
        return "ended"
    if blackout_after_battle(before, after, battle_wipe_seen=battle_wipe_seen):
        return "blackout"
    result = after.get("battle_result")
    alive = party_has_living(after) or (
        not real_party(after) and party_has_living(before)
    )
    if result == 1:
        return "ended"
    if via_run:
        newly_ran = result == 2 and before.get("battle_result") != 2
        if alive and (run_confirmed or newly_ran):
            return "escaped"
        return "ended"
    if result == 0 and (last_enemy_hp == 0 or last_enemy_hp is None):
        return "won" if alive else "ended"
    if last_enemy_hp == 0 and alive:
        return "won"
    if alive and result is None and last_enemy_hp in (0, None):
        return "won"
    return "ended"


def two_option_menu_ready(pokemon: Mapping[str, Any]) -> bool:
    """True when a Gen 1 YES/NO box is drawn and waiting for A/B."""
    text_state = label_int(pokemon, "text_state")
    max_item = label_int(pokemon, "max_menu_item")
    cursor = label_int(pokemon, "menu_state")
    watched = label_int(pokemon, "menu_watched_keys")
    exit_method = label_int(pokemon, "menu_exit_method")
    top_y = label_int(pokemon, "top_menu_y")
    if isinstance(exit_method, int) and exit_method in {
        TWO_OPTION_CHOSE_FIRST,
        TWO_OPTION_CHOSE_SECOND,
    }:
        return False
    if isinstance(watched, int) and (watched & (PAD_A | PAD_B)) == 0:
        return False
    if isinstance(cursor, int) and cursor not in {0, 1}:
        return False
    if isinstance(text_state, int):
        if text_state != TEXT_BOX_TWO_OPTION:
            return False
        return max_item in {None, YES_NO_MAX_MENU_ITEM}
    return (
        max_item == YES_NO_MAX_MENU_ITEM
        and isinstance(top_y, int)
        and top_y not in {0, BATTLE_ACTION_MENU_Y}
    )


def battle_menu_labels_ready(pokemon: Mapping[str, Any]) -> bool:
    return all(
        label_int(pokemon, key) is not None
        for key in ("menu_state", "max_menu_item", "top_menu_x", "top_menu_y")
    )


def active_battle_mon(status: Mapping[str, Any] | None) -> dict[str, Any] | None:
    battle = (status or {}).get("battle")
    if not isinstance(battle, dict):
        return None
    mine = battle.get("my")
    return mine if isinstance(mine, dict) else None


def active_battle_mon_loaded(state: Mapping[str, Any]) -> bool:
    status = state.get("status") or {}
    mine = active_battle_mon(status)
    if mine is None:
        return False
    return bool(mine.get("species") or mine.get("moves") or mine.get("hp") is not None)


def battle_text_box_up(pokemon: Mapping[str, Any]) -> bool:
    font_loaded = label_int(pokemon, "font_loaded")
    window_y = label_int(pokemon, "window_y")
    if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
        return True
    return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y


def battle_move_menu_open(pokemon: Mapping[str, Any]) -> bool:
    cursor = label_int(pokemon, "menu_state")
    max_item = label_int(pokemon, "max_menu_item")
    return (
        label_int(pokemon, "top_menu_y") == BATTLE_MOVE_MENU_Y
        and label_int(pokemon, "top_menu_x") == BATTLE_MOVE_MENU_X
        and isinstance(cursor, int)
        and cursor >= 1
        and isinstance(max_item, int)
        and max_item >= 2
    )


def safari_battle_menu_open(pokemon: Mapping[str, Any]) -> bool:
    return (
        bool(label_int(pokemon, "in_battle"))
        and label_int(pokemon, "top_menu_y") == BATTLE_ACTION_MENU_Y
        and label_int(pokemon, "max_menu_item") == 1
        and label_int(pokemon, "top_menu_x")
        in {BATTLE_SAFARI_MENU_LEFT_X, BATTLE_SAFARI_MENU_RIGHT_X}
    )


def battle_action_menu_open(pokemon: Mapping[str, Any]) -> bool:
    return (
        bool(label_int(pokemon, "in_battle"))
        and label_int(pokemon, "top_menu_y") == BATTLE_ACTION_MENU_Y
        and label_int(pokemon, "max_menu_item") == 1
        and not safari_battle_menu_open(pokemon)
    )


def battle_input_menu_bytes(
    pokemon: Mapping[str, Any],
    *,
    two_option_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready,
) -> bool:
    top_y = label_int(pokemon, "top_menu_y")
    top_x = label_int(pokemon, "top_menu_x")
    if battle_action_menu_open(pokemon) or battle_move_menu_open(pokemon):
        return True
    if top_x == BATTLE_LEARN_MENU_X and top_y in {BATTLE_LEARN_MENU_Y, BATTLE_FORGET_MENU_Y}:
        return True
    if top_y == BATTLE_PARTY_MENU_Y and top_x == BATTLE_PARTY_MENU_X:
        return True
    if top_y == BATTLE_ITEM_MENU_Y and top_x == BATTLE_ITEM_MENU_X:
        return True
    return two_option_ready(pokemon)


def battle_message_box_up(
    pokemon: Mapping[str, Any],
    *,
    two_option_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready,
) -> bool:
    """True when pret PrintText owns the battle dialogue box."""
    text_state = label_int(pokemon, "text_state")
    if isinstance(text_state, int):
        return text_state == TEXT_BOX_MESSAGE
    if battle_input_menu_bytes(pokemon, two_option_ready=two_option_ready):
        return False
    return battle_text_box_up(pokemon)


def battle_phase(
    state: Mapping[str, Any],
    *,
    battle_wipe_seen: bool = False,
    two_option_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready,
) -> str:
    """Classify the live Gen 1 battle from RAM/menu bytes.

    Phases: intro, text, action_menu, move_select, party_menu, item_menu,
    resolving, faint_switch, yes_no, learn_move, safari_menu, ended, blackout.
    """
    status = state.get("status") or {}
    pokemon = state.get("pokemon") or {}
    battle = status.get("battle") if isinstance(status.get("battle"), dict) else None
    in_battle = bool(battle) or bool(label_int(pokemon, "in_battle"))
    if not in_battle:
        if party_all_fainted(status) or battle_wipe_seen:
            return "blackout"
        return "ended"

    top_y = label_int(pokemon, "top_menu_y")
    top_x = label_int(pokemon, "top_menu_x")
    max_item = label_int(pokemon, "max_menu_item")
    mine = active_battle_mon(status)
    my_hp = mine.get("hp") if isinstance(mine, dict) else None
    my_loaded = active_battle_mon_loaded(state)
    if safari_battle_menu_open(pokemon) and not battle_message_box_up(
        pokemon, two_option_ready=two_option_ready
    ):
        return "safari_menu"
    if two_option_ready(pokemon):
        return "yes_no"
    if not my_loaded:
        return "intro"

    if (
        top_x == BATTLE_LEARN_MENU_X
        and top_y in {BATTLE_LEARN_MENU_Y, BATTLE_FORGET_MENU_Y}
        and isinstance(max_item, int)
        and max_item >= 2
    ):
        return "learn_move"
    if battle_move_menu_open(pokemon):
        if label_int(pokemon, "move_menu_type") == 2:
            return "learn_move"
        return "move_select"
    menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
    action_menu_corroborated = (
        isinstance(menu, Mapping) and menu.get("kind") == "battle_action"
    )
    if battle_action_menu_open(pokemon) and (
        action_menu_corroborated
        or not battle_message_box_up(pokemon, two_option_ready=two_option_ready)
    ):
        return "action_menu"
    if top_y == BATTLE_PARTY_MENU_Y and top_x == BATTLE_PARTY_MENU_X:
        if (not my_loaded) or my_hp == 0:
            return "faint_switch"
        return "party_menu"
    if top_y == BATTLE_ITEM_MENU_Y and top_x == BATTLE_ITEM_MENU_X:
        return "item_menu"

    if my_hp == 0:
        return "faint_switch" if top_y == BATTLE_PARTY_MENU_Y else "text"
    enemy_hp = battle.get("enemy_hp") if isinstance(battle, dict) else None
    if enemy_hp == 0:
        return "text"
    if battle_text_box_up(pokemon):
        return "text"
    if (max_item or 0) == 0 and (top_y or 0) == 0:
        if (
            label_int(pokemon, "font_loaded") is None
            and label_int(pokemon, "window_y") is None
        ):
            return "text"
        return "resolving"
    return "text"


def battle_move_entry(battle: Mapping[str, Any], slot: int) -> dict[str, Any] | None:
    for move in (battle.get("my") or {}).get("moves") or []:
        if move.get("slot") == slot:
            return move
    return None


def slot_pp(battle: Mapping[str, Any] | None, slot: int) -> int | None:
    entry = battle_move_entry(battle or {}, slot)
    if not entry:
        return None
    pp = entry.get("pp")
    return pp if isinstance(pp, int) else None


def read_selected_battle_move(
    pokemon: Mapping[str, Any],
) -> tuple[int | None, int | None, str | None]:
    move_id = label_int(pokemon, "player_selected_move")
    if not move_id:
        move_id = label_int(pokemon, "player_move_num") or None
    index = label_int(pokemon, "player_move_list_index")
    slot = index + 1 if isinstance(index, int) and index >= 0 else None
    if move_id == STRUGGLE_MOVE_ID:
        slot = None
    name = MOVE_NAMES.get(move_id) if isinstance(move_id, int) and move_id else None
    return move_id, slot, name


def fight_committed_struggle(pokemon: Mapping[str, Any], battle: Mapping[str, Any]) -> bool:
    if label_int(pokemon, "player_selected_move") == STRUGGLE_MOVE_ID:
        return True
    moves = (battle.get("my") or {}).get("moves") or []
    return bool(moves) and all(not move.get("pp") for move in moves)


def normalize_item_name(name: str) -> str:
    cleaned = _BAG_QTY_SUFFIX_RE.sub("", name.strip())
    cleaned = cleaned.replace("é", "e").replace("É", "e").lower()
    return _NON_ALNUM_RE.sub("", cleaned)


def find_bag_item(
    bag: list[Any] | None, item_name: str
) -> tuple[int, dict[str, Any]] | None:
    wanted = normalize_item_name(item_name)
    if not wanted or not isinstance(bag, list):
        return None
    for index, entry in enumerate(bag):
        if not isinstance(entry, dict):
            continue
        qty = entry.get("quantity")
        if isinstance(qty, int) and qty <= 0:
            continue
        entry_name = entry.get("name")
        if isinstance(entry_name, str) and normalize_item_name(entry_name) == wanted:
            return index, entry
    return None


def bag_item_quantity(
    status: Mapping[str, Any], canonical_name: str, item_id: Any = None
) -> int:
    wanted = normalize_item_name(canonical_name)
    bag = status.get("bag")
    if not isinstance(bag, list):
        return 0
    for entry in bag:
        if not isinstance(entry, dict):
            continue
        if item_id is not None and entry.get("id") == item_id:
            qty = entry.get("quantity")
            return qty if isinstance(qty, int) else 0
        entry_name = entry.get("name")
        if isinstance(entry_name, str) and normalize_item_name(entry_name) == wanted:
            qty = entry.get("quantity")
            return qty if isinstance(qty, int) else 0
    return 0


def is_poke_ball_item(name: str, item_id: Any = None) -> bool:
    if isinstance(item_id, int) and item_id in POKE_BALL_ITEM_IDS:
        return True
    return normalize_item_name(name) in POKE_BALL_NORMALIZED_NAMES


def is_trainer_battle(
    status: Mapping[str, Any], pokemon: Mapping[str, Any]
) -> bool:
    battle = status.get("battle")
    if isinstance(battle, Mapping) and battle.get("kind") == "trainer":
        return True
    if label_int(pokemon, "in_battle") == 2:
        return True
    flags7 = label_int(pokemon, "status_flags7")
    return bool(isinstance(flags7, int) and (flags7 & BIT_TRAINER_BATTLE))


def active_party_slot(
    status: Mapping[str, Any], pokemon: Mapping[str, Any]
) -> int | None:
    mine = active_battle_mon(status)
    if isinstance(mine, Mapping):
        raw_slot = mine.get("slot")
        if isinstance(raw_slot, int) and 1 <= raw_slot <= 6:
            return raw_slot
    mon_num = label_int(pokemon, "player_mon_number")
    if isinstance(mon_num, int) and 0 <= mon_num < 6:
        return mon_num + 1
    if not isinstance(mine, Mapping):
        return None
    party = real_party(status)
    if not party:
        return None
    if len(party) == 1:
        return 1
    matches: list[int] = []
    for idx, mon in enumerate(party, start=1):
        if (
            mon.get("species") == mine.get("species")
            and mon.get("level") == mine.get("level")
            and mon.get("hp") == mine.get("hp")
            and mon.get("max_hp") == mine.get("max_hp")
        ):
            matches.append(idx)
    if len(matches) == 1:
        return matches[0]
    return None


def _menu_item_matches(displayed: str, canonical_name: str) -> bool:
    norm_disp = normalize_item_name(displayed)
    norm_target = normalize_item_name(canonical_name)
    if not norm_disp or not norm_target:
        return False
    if norm_disp == norm_target:
        return True
    if (norm_disp.startswith("hm") or norm_disp.startswith("tm")) and norm_target.startswith(norm_disp):
        return True
    return False


def _battle_party_switch_submenu_index(
    pokemon: Mapping[str, Any], menu: Mapping[str, Any] | None
) -> int | None:
    if isinstance(menu, Mapping):
        items = menu.get("items")
        if isinstance(items, list):
            for idx, item in enumerate(items):
                if isinstance(item, str) and item.strip().upper() == "SWITCH":
                    return idx
    top_y = label_int(pokemon, "top_menu_y")
    top_x = label_int(pokemon, "top_menu_x")
    max_item = label_int(pokemon, "max_menu_item")
    if (
        top_y in {0x0B, 0x0C}
        and isinstance(top_x, int)
        and top_x >= 0x0B
        and max_item in {1, 2}
        and not battle_action_menu_open(pokemon)
        and not battle_move_menu_open(pokemon)
        and not two_option_menu_ready(pokemon)
    ):
        return 0
    return None


def _is_battle_party_roster(
    pokemon: Mapping[str, Any],
    menu: Mapping[str, Any] | None,
    *,
    two_option_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready,
) -> bool:
    if _battle_party_switch_submenu_index(pokemon, menu) is not None:
        return False
    if isinstance(menu, Mapping):
        if menu.get("kind") == "party":
            items = menu.get("items")
            if isinstance(items, list) and not any(
                isinstance(i, str) and i.strip().upper() in {"SWITCH", "STATS", "SUMMARY"}
                for i in items
            ):
                return True
        return False
    if battle_message_box_up(pokemon, two_option_ready=two_option_ready):
        return False
    top_y = label_int(pokemon, "top_menu_y")
    top_x = label_int(pokemon, "top_menu_x")
    return top_y == BATTLE_PARTY_MENU_Y and top_x == BATTLE_PARTY_MENU_X


def _battle_bag_use_submenu_index(menu: Mapping[str, Any] | None) -> int | None:
    if not isinstance(menu, Mapping) or menu.get("scroll_offset") is not None:
        return None
    items = menu.get("items")
    if not isinstance(items, list):
        return None
    upper = [i.strip().upper() for i in items if isinstance(i, str)]
    if "USE" in upper and set(upper) <= {"USE", "TOSS", "CANCEL", "GIVE"}:
        return upper.index("USE")
    return None


def _is_battle_item_list(
    pokemon: Mapping[str, Any],
    menu: Mapping[str, Any] | None,
    *,
    two_option_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready,
) -> bool:
    if _battle_bag_use_submenu_index(menu) is not None:
        return False
    if isinstance(menu, Mapping):
        if menu.get("kind") == "bag" and menu.get("scroll_offset") is not None:
            return True
        if menu.get("kind") not in {"bag", "menu"}:
            return False
    if battle_message_box_up(pokemon, two_option_ready=two_option_ready):
        return False
    top_y = label_int(pokemon, "top_menu_y")
    top_x = label_int(pokemon, "top_menu_x")
    return top_y == BATTLE_ITEM_MENU_Y and top_x == BATTLE_ITEM_MENU_X


def _is_switch_yes_no(
    status: Mapping[str, Any], pokemon: Mapping[str, Any]
) -> bool:
    normalized = _normalize_screen_text(status.get("screen_text"))
    if normalized and _SWITCH_PROMPT_TEXT_RE.search(normalized):
        return True
    mine = active_battle_mon(status)
    if isinstance(mine, Mapping) and mine.get("hp") == 0:
        return True
    return False


@dataclass(frozen=True)
class BattleEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    should_stop: Callable[[], bool]
    two_option_menu_ready: Callable[[Mapping[str, Any]], bool] = two_option_menu_ready
    eval_mode: Callable[[], bool] = lambda: False


class BattleController:
    """Drives Gen 1 battle phase classification, FIGHT move selection, and run_away."""

    def __init__(self, env: BattleEnv) -> None:
        self._env = env
        self.battle_wipe_seen: bool = False
        self.last_enemy_hp: int | None = None
        self.run_confirmed: bool = False

    def note_battle_wipe(self, status: Mapping[str, Any] | None) -> None:
        if party_all_fainted(status):
            self.battle_wipe_seen = True

    def blackout_after_battle(
        self, before: Mapping[str, Any], after: Mapping[str, Any]
    ) -> bool:
        return blackout_after_battle(
            before, after, battle_wipe_seen=self.battle_wipe_seen
        )

    def battle_end_outcome(
        self,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        *,
        via_run: bool,
        last_enemy_hp: Any = None,
        run_confirmed: bool = False,
    ) -> str:
        return battle_end_outcome(
            before,
            after,
            via_run=via_run,
            last_enemy_hp=last_enemy_hp,
            run_confirmed=run_confirmed,
            battle_wipe_seen=self.battle_wipe_seen,
        )

    def active_battle_mon_loaded(self, state: Mapping[str, Any] | None = None) -> bool:
        current = state if state is not None else self._env.state()
        return active_battle_mon_loaded(current)

    def battle_phase(self, state: Mapping[str, Any] | None = None) -> str:
        current = state if state is not None else self._env.state()
        return battle_phase(
            current,
            battle_wipe_seen=self.battle_wipe_seen,
            two_option_ready=self._env.two_option_menu_ready,
        )

    def _battle_message_box_up(self, pokemon: Mapping[str, Any]) -> bool:
        return battle_message_box_up(
            pokemon, two_option_ready=self._env.two_option_menu_ready
        )

    def _battle_pp_dropped(self, slot: int, before_pp: int | None) -> bool:
        if not isinstance(before_pp, int):
            return False
        after_pp = slot_pp(self._env.status().get("battle") or {}, slot)
        return isinstance(after_pp, int) and after_pp < before_pp

    def _battle_turn_resolved(
        self,
        *,
        slot: int,
        before_pp: int | None,
        before_enemy: Any,
        before_mine: Any,
        committed: bool,
    ) -> bool:
        if self._battle_pp_dropped(slot, before_pp):
            return True
        state = self._env.state()
        status = state.get("status") or {}
        phase = self.battle_phase(state)
        if phase in {"ended", "blackout"}:
            return committed
        if not committed:
            return False
        if phase in {"action_menu", "faint_switch", "yes_no", "learn_move"}:
            return True
        battle = status.get("battle") or {}
        enemy_hp = battle.get("enemy_hp")
        my_hp = (battle.get("my") or {}).get("hp")
        if isinstance(before_enemy, int) and isinstance(enemy_hp, int) and enemy_hp != before_enemy:
            return True
        if isinstance(before_mine, int) and isinstance(my_hp, int) and my_hp != before_mine:
            return True
        return False

    @staticmethod
    def _battle_transition_result(slot: int, phase: str) -> dict[str, Any]:
        return {
            "status": "in_transition",
            "phase": phase,
            "used_slot": slot,
            "battle_over": False,
        }

    @staticmethod
    def _battle_yes_no_result(slot: int) -> dict[str, Any]:
        return {
            "status": "yes_no",
            "phase": "yes_no",
            "used_slot": slot,
            "battle_over": False,
        }

    def _battle_choice_or_transition_result(self, slot: int, phase: str) -> dict[str, Any]:
        if phase == "yes_no":
            return self._battle_yes_no_result(slot)
        return self._battle_transition_result(slot, phase)

    def _press_battle(self, button: str, frames: int = BATTLE_MENU_SETTLE_FRAMES) -> None:
        self._env.press(button)
        self._env.sequence([{"type": "wait", "frames": frames}])

    def _open_gen1_fight_menu(self) -> str:
        """Drive the battle to the FIGHT list from the live phase."""
        fight_opened = False
        fight_before_text = ""
        fight_before_my_hp: Any = None
        fight_before_enemy_hp: Any = None
        fight_before_status: Any = None
        fight_before_enemy_status: Any = None
        fight_before_pp: tuple[tuple[Any, Any], ...] = ()
        fight_left_action_menu = False
        fight_wait_polls = 0
        for _ in range(MAX_BATTLE_MENU_POLLS):
            if self._env.should_stop():
                return "failed"
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            battle = status.get("battle") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            phase = self.battle_phase(state)
            loaded = self.active_battle_mon_loaded(state)
            dialogue = self._battle_message_box_up(pokemon)
            move_menu_live = (
                not dialogue
                or (isinstance(menu, Mapping) and menu.get("kind") == "battle_move")
            )
            action_menu_live = (
                not dialogue
                or (isinstance(menu, Mapping) and menu.get("kind") == "battle_action")
            )
            if phase in {"ended", "blackout"}:
                if fight_opened:
                    self.note_battle_wipe(status)
                    self._note_live_enemy_hp(status)
                    if fight_committed_struggle(pokemon, battle):
                        return "struggle"
                    return "locked_move"
                return "ended"
            if loaded and move_menu_live and (
                phase == "move_select" or battle_move_menu_open(pokemon)
            ):
                return "moves"
            if fight_opened:
                self.note_battle_wipe(status)
                self._note_live_enemy_hp(status)
                if fight_committed_struggle(pokemon, battle):
                    return "struggle"
                fight_wait_polls += 1
                cur_text = _normalize_screen_text(status.get("screen_text"))
                cur_my_hp = (battle.get("my") or {}).get("hp")
                cur_enemy_hp = battle.get("enemy_hp")
                cur_status = (battle.get("my") or {}).get("status")
                cur_enemy_status = battle.get("enemy_status")
                cur_pp = tuple(
                    (m.get("slot"), m.get("pp"))
                    for m in ((battle.get("my") or {}).get("moves") or [])
                    if isinstance(m, Mapping)
                )
                hp_changed = (
                    isinstance(fight_before_my_hp, int)
                    and isinstance(cur_my_hp, int)
                    and cur_my_hp != fight_before_my_hp
                ) or (
                    isinstance(fight_before_enemy_hp, int)
                    and isinstance(cur_enemy_hp, int)
                    and cur_enemy_hp != fight_before_enemy_hp
                )
                status_changed = (
                    cur_status != fight_before_status
                    or cur_enemy_status != fight_before_enemy_status
                )
                pp_changed = bool(fight_before_pp) and cur_pp != fight_before_pp
                action_menu_now = (
                    loaded
                    and action_menu_live
                    and (phase == "action_menu" or battle_action_menu_open(pokemon))
                )
                text_changed = bool(fight_before_text) and cur_text != fight_before_text
                if not action_menu_now or text_changed:
                    fight_left_action_menu = True
                if hp_changed or status_changed or pp_changed:
                    return "locked_move_resolved" if action_menu_now else "locked_move"
                if phase in BATTLE_CHOICE_PHASES:
                    return "locked_move"
                if (dialogue and not action_menu_now) or (
                    text_changed and bool(cur_text)
                ):
                    return "locked_move"
                if fight_left_action_menu and action_menu_now:
                    return "locked_move_resolved"
                if fight_left_action_menu and fight_wait_polls >= 2:
                    return "locked_move"
                if (
                    action_menu_now
                    and not fight_left_action_menu
                    and fight_wait_polls >= MAX_FIGHT_OPEN_STATIC_POLLS
                ):
                    return "failed"
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if (
                loaded
                and action_menu_live
                and (phase == "action_menu" or battle_action_menu_open(pokemon))
            ):
                if label_int(pokemon, "top_menu_x") == BATTLE_ACTION_MENU_RIGHT_X:
                    self._press_battle("LEFT")
                    continue
                cursor = label_int(pokemon, "menu_state")
                if cursor == 1:
                    self._press_battle("UP")
                    continue
                if cursor == 0:
                    fight_before_text = _normalize_screen_text(status.get("screen_text"))
                    fight_before_my_hp = (battle.get("my") or {}).get("hp")
                    fight_before_enemy_hp = battle.get("enemy_hp")
                    fight_before_status = (battle.get("my") or {}).get("status")
                    fight_before_enemy_status = battle.get("enemy_status")
                    fight_before_pp = tuple(
                        (m.get("slot"), m.get("pp"))
                        for m in ((battle.get("my") or {}).get("moves") or [])
                        if isinstance(m, Mapping)
                    )
                    fight_left_action_menu = False
                    fight_wait_polls = 0
                    self._press_battle("A")
                    fight_opened = True
                    continue
                self._press_battle("UP")
                continue
            if phase in BATTLE_CHOICE_PHASES:
                return "transition"
            backout_menu_live = (
                not dialogue
                or (
                    isinstance(menu, Mapping)
                    and (
                        (phase == "party_menu" and menu.get("kind") == "party")
                        or (phase == "item_menu" and menu.get("kind") == "bag")
                    )
                )
            )
            if backout_menu_live and phase in BATTLE_BACK_OUT_PHASES:
                self._press_battle("B")
                continue
            if dialogue or phase in {"intro", "text", "resolving"}:
                self._press_battle("A")
                continue
            self._press_battle("A")
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") or {}
        menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
        phase = self.battle_phase(state)
        dialogue = self._battle_message_box_up(pokemon)
        move_menu_live = (
            not dialogue
            or (isinstance(menu, Mapping) and menu.get("kind") == "battle_move")
        )
        action_menu_live = (
            not dialogue
            or (isinstance(menu, Mapping) and menu.get("kind") == "battle_action")
        )
        if (
            self.active_battle_mon_loaded(state)
            and move_menu_live
            and (phase == "move_select" or battle_move_menu_open(pokemon))
        ):
            return "moves"
        if fight_opened and fight_committed_struggle(pokemon, battle):
            return "struggle"
        if phase in {"ended", "blackout"}:
            return "locked_move" if fight_opened else "ended"
        if fight_opened and fight_left_action_menu:
            action_menu_now = (
                self.active_battle_mon_loaded(state)
                and action_menu_live
                and (phase == "action_menu" or battle_action_menu_open(pokemon))
            )
            return "locked_move_resolved" if action_menu_now else "locked_move"
        if phase in BATTLE_TRANSITIONAL_PHASES or not self.active_battle_mon_loaded(state):
            return "transition"
        return "failed"

    def _move_fight_cursor(self, slot: int) -> bool:
        for _ in range(MAX_BATTLE_MOVE_CURSOR_STEPS):
            pokemon = self._env.state().get("pokemon") or {}
            if not battle_move_menu_open(pokemon):
                return False
            cursor = label_int(pokemon, "menu_state")
            if cursor == slot:
                return True
            if not isinstance(cursor, int):
                return False
            self._press_battle("DOWN" if cursor < slot else "UP", frames=15)
        pokemon = self._env.state().get("pokemon") or {}
        return (
            battle_move_menu_open(pokemon)
            and label_int(pokemon, "menu_state") == slot
        )

    def _battle_move_legacy(self, slot: int) -> dict[str, Any]:
        """Fire Red / unlabeled fallback: open-loop FIGHT presses."""
        status = self._env.status()
        battle = status.get("battle") or {}
        before_enemy = battle.get("enemy_hp")
        before_mine = (battle.get("my") or {}).get("hp")
        self.battle_wipe_seen = False
        self.run_confirmed = False
        self.last_enemy_hp = before_enemy if isinstance(before_enemy, int) else None
        self.note_battle_wipe(status)
        for button in ("B", "UP", "LEFT"):
            self._env.press(button)
            self._env.sequence([{"type": "wait", "frames": 20}])
        self._env.press("A")
        self._env.sequence([{"type": "wait", "frames": 30}])
        cursor = (self._env.state().get("pokemon") or {}).get("menu_state")
        target = slot - 1
        if isinstance(cursor, int) and 0 <= cursor <= 3:
            delta = target - cursor
            button = "DOWN" if delta > 0 else "UP"
            for _ in range(abs(delta)):
                self._env.press(button)
                self._env.sequence([{"type": "wait", "frames": 15}])
        self._env.press("A")
        self._env.sequence([{"type": "wait", "frames": 300}])
        self._env.press("A")
        self._env.sequence([{"type": "wait", "frames": 120}])
        after = self._env.status()
        self.note_battle_wipe(after)
        if after.get("battle"):
            enemy_hp = (after.get("battle") or {}).get("enemy_hp")
            if isinstance(enemy_hp, int):
                self.last_enemy_hp = enemy_hp
        if not after.get("battle"):
            for _ in range(3):
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": 60}])
            after = self._env.status()
            self.note_battle_wipe(after)
        after_battle = after.get("battle") or {}
        result: dict[str, Any] = {
            "used_slot": slot,
            "battle_over": not after.get("battle"),
            "enemy_hp": after_battle.get("enemy_hp"),
            "enemy_hp_before": before_enemy,
            "my_hp": (after_battle.get("my") or {}).get("hp"),
            "my_hp_before": before_mine,
        }
        if result["battle_over"]:
            result["outcome"] = self.battle_end_outcome(
                status, after, via_run=False, last_enemy_hp=self.last_enemy_hp
            )
            result["hint"] = "battle ended — press A a few times to clear messages, then continue"
        return result

    def _live_battle_move(self, slot: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        battle = self._env.status().get("battle") or {}
        return battle, battle_move_entry(battle, slot)

    def _reject_open_fight_list(
        self, slot: int, error: str, wanted: dict[str, Any] | None
    ) -> dict[str, Any]:
        self._press_battle("B")
        pokemon = self._env.state().get("pokemon") or {}
        move_id, selected_slot, selected_name = read_selected_battle_move(pokemon)
        return {
            "error": error,
            "used_slot": slot,
            "selected_slot": selected_slot,
            "selected_move": selected_name or (wanted or {}).get("name"),
            "selected_move_id": move_id,
        }

    def _note_live_enemy_hp(self, status: Mapping[str, Any] | None) -> None:
        battle = (status or {}).get("battle") or {}
        enemy_hp = battle.get("enemy_hp")
        if isinstance(enemy_hp, int):
            self.last_enemy_hp = enemy_hp

    def _flush_battle_turn(
        self, *, left_stale_menu: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Wait out the committed turn from live phase without re-selecting FIGHT."""
        after_state = self._env.state()
        for _ in range(MAX_BATTLE_RESOLVE_POLLS):
            if self._env.should_stop():
                break
            after_state = self._env.state()
            after = after_state.get("status") or {}
            pokemon = after_state.get("pokemon") or {}
            self.note_battle_wipe(after)
            self._note_live_enemy_hp(after)
            phase = self.battle_phase(after_state)
            dialogue = self._battle_message_box_up(pokemon)
            party_wiped = party_all_fainted(after)
            leftover_fight = phase in {"action_menu", "move_select"}
            choice_prompt = phase in BATTLE_CHOICE_PHASES or phase in BATTLE_BACK_OUT_PHASES
            if dialogue or party_wiped or not leftover_fight:
                left_stale_menu = True
            if phase == "ended" or (phase == "blackout" and not after.get("battle")):
                break
            if self._env.eval_mode() and label_int(pokemon, "in_battle") == 0:
                break
            if leftover_fight and dialogue:
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if leftover_fight and not left_stale_menu:
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if left_stale_menu and leftover_fight and not dialogue:
                break
            if choice_prompt:
                break
            if (
                dialogue
                or party_wiped
                or phase in {"text", "resolving", "intro"}
                or (
                    not battle_action_menu_open(pokemon)
                    and not battle_move_menu_open(pokemon)
                )
            ):
                self._env.press("A")
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
        if self._env.eval_mode():
            after_state, after, after_pk = self._state_and_status()
            self.note_battle_wipe(after)
            self._note_live_enemy_hp(after)
            if self._is_strictly_in_battle(after, after_pk):
                after_state, after = self._settle_eval_battle_text(after_state, after)
                after_state, after = self._drain_eval_post_ko_boxes(after_state, after)
            after_state, after, after_pk = self._state_and_status()
            if not after.get("battle") and not label_int(after_pk, "in_battle"):
                if not self._is_settled_overworld_after_run(after, after_pk):
                    self._drain_run_exit_wait_only()
                    after_state, after, after_pk = self._state_and_status()
            self.note_battle_wipe(after)
            self._note_live_enemy_hp(after)
        else:
            after = after_state.get("status") or {}
            self.note_battle_wipe(after)
            self._note_live_enemy_hp(after)
            if not after.get("battle"):
                for _ in range(3):
                    after_state = self._env.state()
                    if self._env.two_option_menu_ready(after_state.get("pokemon") or {}):
                        break
                    self._env.press("A")
                    self._env.sequence([{"type": "wait", "frames": 60}])
                after_state = self._env.state()
                after = after_state.get("status") or {}
                self.note_battle_wipe(after)
                self._note_live_enemy_hp(after)
        return after_state, after

    @staticmethod
    def _is_strictly_in_battle(
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
    ) -> bool:
        raw_in_battle = label_int(pokemon, "in_battle")
        if raw_in_battle is not None:
            return raw_in_battle != 0
        return bool(status.get("battle"))

    def _is_corroborated_battle_menu(
        self,
        state: Mapping[str, Any],
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
    ) -> bool:
        if status.get("menu") is not None:
            return True
        if self._env.two_option_menu_ready(pokemon):
            return True
        raw_text = status.get("screen_text")
        text = raw_text if isinstance(raw_text, str) else ""
        if "▶" in text or "▷" in text:
            return True
        effective_state: Mapping[str, Any] = (
            state
            if state.get("status") is status
            else {"status": status, "pokemon": pokemon}
        )
        phase = self.battle_phase(effective_state)
        if phase in {"faint_switch", "learn_move", "yes_no"}:
            return True
        if _is_battle_party_roster(
            pokemon, None, two_option_ready=self._env.two_option_menu_ready
        ):
            return True
        if not self._battle_message_box_up(pokemon):
            wram_battle_menu = safari_battle_menu_open(pokemon) or (
                active_battle_mon_loaded(effective_state)
                and (
                    battle_action_menu_open(pokemon)
                    or battle_move_menu_open(pokemon)
                )
            )
            if wram_battle_menu:
                battle = status.get("battle")
                enemy_hp = battle.get("enemy_hp") if isinstance(battle, Mapping) else None
                if not text.strip() and enemy_hp != 0 and phase in {
                    "action_menu",
                    "move_select",
                    "safari_menu",
                }:
                    return True
        return False

    def _is_scrolling_battle_text(
        self,
        state: Mapping[str, Any],
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
    ) -> bool:
        if not self._is_strictly_in_battle(status, pokemon):
            return False
        raw_text = status.get("screen_text")
        if (
            not isinstance(raw_text, str)
            or not raw_text.strip()
            or "▼" in raw_text
            or bool(_LEVEL_UP_STAT_BOX_RE.search(raw_text))
        ):
            return False
        if self._is_corroborated_battle_menu(state, status, pokemon):
            return False
        return True

    def _is_ko_or_empty_battle_transition(
        self,
        state: Mapping[str, Any],
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
    ) -> bool:
        if not self._is_strictly_in_battle(status, pokemon):
            return False
        raw_text = status.get("screen_text")
        text = raw_text if isinstance(raw_text, str) else ""
        if "▼" in text or bool(_LEVEL_UP_STAT_BOX_RE.search(text)):
            return False
        if self._is_corroborated_battle_menu(state, status, pokemon):
            return False
        if not text.strip():
            return True
        battle = status.get("battle")
        return isinstance(battle, Mapping) and battle.get("enemy_hp") == 0

    def _should_dismiss_post_ko_box(
        self,
        state: Mapping[str, Any],
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
        *,
        saw_ko: bool,
    ) -> bool:
        if not self._is_strictly_in_battle(status, pokemon):
            return False
        if self._is_corroborated_battle_menu(state, status, pokemon):
            return False
        raw_text = status.get("screen_text")
        text = raw_text if isinstance(raw_text, str) else ""
        if "▼" not in text and not _LEVEL_UP_STAT_BOX_RE.search(text):
            return False
        battle = status.get("battle")
        enemy_hp = battle.get("enemy_hp") if isinstance(battle, Mapping) else None
        return (
            enemy_hp == 0
            or saw_ko
            or bool(_POST_KO_WAITING_TEXT_RE.search(text))
        )

    def _drain_eval_post_ko_boxes(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        saw_ko = False
        unchanged_presses = 0
        for _ in range(MAX_POST_KO_DISMISS_PRESSES):
            if self._env.should_stop():
                break
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            battle = status.get("battle")
            enemy_hp = battle.get("enemy_hp") if isinstance(battle, Mapping) else None
            if enemy_hp == 0:
                saw_ko = True
            if not self._should_dismiss_post_ko_box(
                state, status, pokemon, saw_ko=saw_ko
            ):
                break
            raw_frame = state.get("frame")
            prev_frame = (
                raw_frame
                if isinstance(raw_frame, int) and not isinstance(raw_frame, bool)
                else None
            )
            prev_text = str(status.get("screen_text") or "")
            prev_in_battle = label_int(pokemon, "in_battle")
            prev_enemy_hp = enemy_hp
            self._env.press("A")
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            if not self._is_strictly_in_battle(status, pokemon):
                break
            state, status = self._settle_eval_battle_text(state, status)
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            if not self._is_strictly_in_battle(status, pokemon):
                break
            cur_frame_raw = state.get("frame")
            cur_frame = (
                cur_frame_raw
                if isinstance(cur_frame_raw, int)
                and not isinstance(cur_frame_raw, bool)
                else None
            )
            if (
                prev_frame is not None
                and cur_frame is not None
                and cur_frame == prev_frame
            ):
                break
            cur_battle = status.get("battle")
            cur_enemy_hp = (
                cur_battle.get("enemy_hp") if isinstance(cur_battle, Mapping) else None
            )
            cur_text = str(status.get("screen_text") or "")
            cur_in_battle = label_int(pokemon, "in_battle")
            if (cur_text, cur_enemy_hp, cur_in_battle) == (
                prev_text,
                prev_enemy_hp,
                prev_in_battle,
            ):
                unchanged_presses += 1
                if unchanged_presses >= 2:
                    break
            else:
                unchanged_presses = 0
        return state, status

    def _settle_eval_battle_text(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        pokemon_raw = state.get("pokemon")
        pokemon = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        ko_or_empty = self._is_ko_or_empty_battle_transition(state, status, pokemon)
        scrolling = self._is_scrolling_battle_text(state, status, pokemon)
        if self._env.should_stop() or not (ko_or_empty or scrolling):
            return state, status

        last_text = str(status.get("screen_text") or "")
        raw_frame = state.get("frame")
        prev_frame = (
            raw_frame
            if isinstance(raw_frame, int) and not isinstance(raw_frame, bool)
            else None
        )
        stable = 0
        for _ in range(BATTLE_TEXT_SETTLE_MAX_POLLS):
            if self._env.should_stop():
                break
            self._env.sequence(
                [{"type": "wait", "frames": BATTLE_TEXT_SETTLE_STEP_FRAMES}]
            )
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            ko_or_empty = self._is_ko_or_empty_battle_transition(state, status, pokemon)
            scrolling = self._is_scrolling_battle_text(state, status, pokemon)
            if not (ko_or_empty or scrolling):
                break
            cur_frame_raw = state.get("frame")
            cur_frame = (
                cur_frame_raw
                if isinstance(cur_frame_raw, int)
                and not isinstance(cur_frame_raw, bool)
                else None
            )
            if (
                prev_frame is not None
                and cur_frame is not None
                and cur_frame == prev_frame
            ):
                break
            prev_frame = cur_frame
            cur_text = str(status.get("screen_text") or "")
            if ko_or_empty:
                last_text = cur_text
                stable = 0
                continue
            if cur_text == last_text:
                stable += 1
                if stable >= 2:
                    break
            else:
                stable = 0
                last_text = cur_text
        return state, status

    def _settle_battle_item_post_state(
        self,
        state: dict[str, Any],
        status: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        pokemon_raw = state.get("pokemon")
        pokemon = dict(pokemon_raw) if isinstance(pokemon_raw, Mapping) else {}
        if status.get("battle") or label_int(pokemon, "in_battle"):
            state, status = self._settle_eval_battle_text(state, status)
            state, status, pokemon = self._state_and_status()
        if not status.get("battle") and not label_int(pokemon, "in_battle"):
            if not self._is_settled_overworld_after_run(status, pokemon) and (
                gen1_rom_loaded(state)
                or self._has_gen1_box_or_control_labels(status, pokemon)
            ):
                self._drain_run_exit_wait_only()
                state, status, _pokemon = self._state_and_status()
        self.note_battle_wipe(status)
        self._note_live_enemy_hp(status)
        return state, status

    def _battle_move_result(
        self,
        *,
        slot: int,
        wanted: dict[str, Any] | None,
        before_enemy: Any,
        before_mine: Any,
        after_state: dict[str, Any],
        after: dict[str, Any],
        struggle: bool = False,
        locked_move: bool = False,
        before_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        after_battle = after.get("battle") or {}
        move_id, selected_slot, selected_name = read_selected_battle_move(
            after_state.get("pokemon") or {}
        )
        if struggle:
            move_id = move_id or STRUGGLE_MOVE_ID
            selected_name = selected_name or "Struggle"
            selected_slot = None
        result: dict[str, Any] = {
            "used_slot": slot,
            "selected_slot": selected_slot,
            "selected_move": selected_name,
            "selected_move_id": move_id,
            "battle_over": not after.get("battle"),
            "enemy_hp": after_battle.get("enemy_hp"),
            "enemy_hp_before": before_enemy,
            "my_hp": (after_battle.get("my") or {}).get("hp"),
            "my_hp_before": before_mine,
        }
        if struggle:
            result["struggle"] = True
        elif locked_move:
            result["locked_move"] = True
            result["via"] = "locked_move"
        elif selected_slot != slot or (
            wanted and wanted.get("name") and selected_name and selected_name != wanted.get("name")
        ):
            result["mismatch"] = True
        if result["battle_over"]:
            result["outcome"] = self.battle_end_outcome(
                before_status or {},
                after,
                via_run=False,
                last_enemy_hp=self.last_enemy_hp,
            )
            result["hint"] = "battle ended — press A a few times to clear messages, then continue"
        return result

    def battle_move(self, slot: int) -> dict[str, Any]:
        slot = max(1, min(4, int(slot)))
        status = self._env.status()
        battle = status.get("battle")
        if not battle:
            return {"error": "not in battle"}
        before_enemy = battle.get("enemy_hp")
        before_mine = (battle.get("my") or {}).get("hp")
        before_pp = slot_pp(battle, slot)
        self.battle_wipe_seen = False
        self.run_confirmed = False
        self.last_enemy_hp = before_enemy if isinstance(before_enemy, int) else None
        self.note_battle_wipe(status)

        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        if not gen1_rom_loaded(state) or not battle_menu_labels_ready(pokemon):
            return self._battle_move_legacy(slot)

        phase = self.battle_phase(state)
        if phase == "yes_no" or self._env.two_option_menu_ready(pokemon):
            return self._battle_yes_no_result(slot)
        if phase in BATTLE_CHOICE_PHASES:
            return self._battle_transition_result(slot, phase)

        last_error = "fight menu did not open"
        wanted: dict[str, Any] | None = None
        committed_struggle = False
        committed_locked_move = False
        locked_move_resolved = False
        committed = False

        def _already_used() -> bool:
            return self._battle_turn_resolved(
                slot=slot,
                before_pp=before_pp,
                before_enemy=before_enemy,
                before_mine=before_mine,
                committed=committed,
            )

        for _ in range(MAX_BATTLE_MOVE_ATTEMPTS):
            if committed or _already_used():
                committed = True
                break
            outcome = self._open_gen1_fight_menu()
            if outcome == "struggle":
                committed_struggle = True
                committed = True
                break
            if outcome in {"locked_move", "locked_move_resolved"}:
                committed_locked_move = True
                locked_move_resolved = outcome == "locked_move_resolved"
                committed = True
                break
            if outcome == "ended":
                committed = committed or _already_used()
                break
            if outcome == "transition":
                if committed or _already_used():
                    committed = True
                    break
                return self._battle_choice_or_transition_result(slot, self.battle_phase())
            if outcome != "moves":
                if committed or _already_used():
                    committed = True
                    break
                last_error = "fight menu did not open"
                if not self.active_battle_mon_loaded():
                    return self._battle_choice_or_transition_result(slot, self.battle_phase())
                continue
            if not self.active_battle_mon_loaded():
                continue
            battle, wanted = self._live_battle_move(slot)
            if before_pp is None:
                before_pp = slot_pp(battle, slot)
                if before_enemy is None:
                    before_enemy = battle.get("enemy_hp")
                if before_mine is None:
                    before_mine = (battle.get("my") or {}).get("hp")
            if wanted is None:
                return self._reject_open_fight_list(slot, f"no move in slot {slot}", None)
            if not wanted.get("pp"):
                name = wanted.get("name") or "move"
                return self._reject_open_fight_list(slot, f"{name} has no PP left", wanted)
            if not self._move_fight_cursor(slot):
                if _already_used():
                    committed = True
                    break
                last_error = "could not move cursor to requested slot"
                self._press_battle("B")
                continue
            pokemon = self._env.state().get("pokemon") or {}
            cursor = label_int(pokemon, "menu_state")
            hovered_id = label_int(pokemon, "player_selected_move")
            if cursor != slot or not battle_move_menu_open(pokemon):
                if _already_used():
                    committed = True
                    break
                last_error = "cursor did not match requested slot"
                self._press_battle("B")
                continue
            expected_name = wanted.get("name")
            hovered_name = MOVE_NAMES.get(hovered_id) if hovered_id else None
            if hovered_name and expected_name and hovered_name != expected_name:
                if _already_used():
                    committed = True
                    break
                last_error = "highlighted move did not match requested slot"
                self._press_battle("B")
                continue
            battle, wanted = self._live_battle_move(slot)
            if wanted is None or not wanted.get("pp"):
                name = (wanted or {}).get("name") or "move"
                return self._reject_open_fight_list(slot, f"{name} has no PP left", wanted)
            self._press_battle("A")
            committed = True
            for _settle in range(MAX_BATTLE_MOVE_CURSOR_STEPS):
                pokemon = self._env.state().get("pokemon") or {}
                cursor = label_int(pokemon, "menu_state")
                if _already_used() or not battle_move_menu_open(pokemon):
                    break
                if cursor != slot:
                    break
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
            pokemon = self._env.state().get("pokemon") or {}
            cursor = label_int(pokemon, "menu_state")
            if (
                battle_move_menu_open(pokemon)
                and cursor == slot
                and not _already_used()
            ):
                committed = False
                last_error = "move selection was rejected"
                continue
            break
        else:
            if committed or _already_used():
                committed = True
            elif not self.active_battle_mon_loaded() or self.battle_phase() in BATTLE_TRANSITIONAL_PHASES:
                return self._battle_choice_or_transition_result(slot, self.battle_phase())
            else:
                pokemon = self._env.state().get("pokemon") or {}
                move_id, selected_slot, selected_name = read_selected_battle_move(pokemon)
                return {
                    "error": last_error,
                    "used_slot": slot,
                    "selected_slot": selected_slot,
                    "selected_move": selected_name,
                    "selected_move_id": move_id,
                }

        after_state, after = self._flush_battle_turn(
            left_stale_menu=locked_move_resolved
        )
        after_pokemon = after_state.get("pokemon") or {}
        used = (
            committed_struggle
            or committed_locked_move
            or _already_used()
            or self._battle_pp_dropped(slot, before_pp)
        )
        if (
            not used
            and after.get("battle")
            and battle_move_menu_open(after_pokemon)
        ):
            move_id, selected_slot, selected_name = read_selected_battle_move(after_pokemon)
            return {
                "error": "move selection was rejected",
                "used_slot": slot,
                "selected_slot": selected_slot,
                "selected_move": selected_name,
                "selected_move_id": move_id,
            }
        if not used and after.get("battle") and not committed:
            phase = self.battle_phase(after_state)
            if phase in BATTLE_TRANSITIONAL_PHASES:
                return self._battle_choice_or_transition_result(slot, phase)
        return self._battle_move_result(
            slot=slot,
            wanted=wanted,
            before_enemy=before_enemy,
            before_mine=before_mine,
            after_state=after_state,
            after=after,
            struggle=committed_struggle,
            locked_move=committed_locked_move,
            before_status=status,
        )

    def _state_and_status(self) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        state = self._env.state()
        raw_status = state.get("status")
        status = (
            dict(raw_status)
            if isinstance(raw_status, Mapping)
            else self._env.status()
        )
        raw_pokemon = state.get("pokemon")
        pokemon = dict(raw_pokemon) if isinstance(raw_pokemon, Mapping) else {}
        return state, status, pokemon

    @staticmethod
    def _has_gen1_box_or_control_labels(
        status: Mapping[str, Any], pokemon: Mapping[str, Any]
    ) -> bool:
        return (
            isinstance(status.get("control"), str)
            or label_int(pokemon, "font_loaded") is not None
            or label_int(pokemon, "window_y") is not None
        )

    @staticmethod
    def _is_settled_overworld_after_run(
        status: Mapping[str, Any], pokemon: Mapping[str, Any]
    ) -> bool:
        if status.get("battle") or bool(label_int(pokemon, "in_battle")):
            return False
        if status.get("menu") is not None:
            return False
        if _normalize_screen_text(status.get("screen_text")):
            return False
        ctrl = status.get("control")
        if isinstance(ctrl, str) and ctrl:
            return ctrl in {"OVERWORLD", "FREE"} and not battle_text_box_up(pokemon)
        has_box_labels = (
            label_int(pokemon, "font_loaded") is not None
            or label_int(pokemon, "window_y") is not None
        )
        return has_box_labels and not battle_text_box_up(pokemon)

    def _drain_run_exit_wait_only(self) -> bool:
        state, _status, _pokemon = self._state_and_status()
        raw_frame = state.get("frame")
        prev_frame = (
            raw_frame
            if isinstance(raw_frame, int) and not isinstance(raw_frame, bool)
            else None
        )
        for _ in range(MAX_RUN_EXIT_DRAIN_POLLS):
            if self._env.should_stop():
                break
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            in_battle = bool(status.get("battle")) or bool(
                label_int(pokemon, "in_battle")
            )
            norm_text = _normalize_screen_text(status.get("screen_text"))
            if not in_battle:
                if self._is_settled_overworld_after_run(status, pokemon):
                    return True
                if (
                    not self._has_gen1_box_or_control_labels(status, pokemon)
                    and not norm_text
                ):
                    return True
            self._env.sequence(
                [{"type": "wait", "frames": RUN_EXIT_DRAIN_STEP_FRAMES}]
            )
            next_state = self._env.state()
            next_frame_raw = next_state.get("frame")
            cur_frame = (
                next_frame_raw
                if isinstance(next_frame_raw, int)
                and not isinstance(next_frame_raw, bool)
                else None
            )
            if prev_frame is not None and cur_frame is not None and cur_frame == prev_frame:
                break
            prev_frame = cur_frame
        _st, final_status, final_pk = self._state_and_status()
        self.note_battle_wipe(final_status)
        return not bool(final_status.get("battle")) and not bool(
            label_int(final_pk, "in_battle")
        )

    def _wait_run_message_finish(
        self, pattern: re.Pattern[str]
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        state, status, pokemon = self._state_and_status()
        raw_text = str(status.get("screen_text") or "")
        last_text = _normalize_screen_text(raw_text)
        if not status.get("battle") or "▼" in raw_text:
            return state, status, pokemon
        stable = 0
        for _ in range(MAX_RUN_TEXT_SETTLE_POLLS):
            if self._env.should_stop():
                break
            self._env.sequence(
                [{"type": "wait", "frames": RUN_TEXT_SETTLE_STEP_FRAMES}]
            )
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            if not status.get("battle"):
                break
            raw_text = str(status.get("screen_text") or "")
            cur_text = _normalize_screen_text(raw_text)
            if "▼" in raw_text or not cur_text or not pattern.search(cur_text):
                break
            if cur_text == last_text:
                stable += 1
                if stable >= 2:
                    break
            else:
                stable = 0
                last_text = cur_text
        return state, status, pokemon

    def _settle_run_escape_text(self) -> bool:
        self.run_confirmed = True
        state, status, pokemon = self._wait_run_message_finish(_RUN_ESCAPED_TEXT_RE)
        dismiss_presses = 0
        raw_frame = state.get("frame")
        prev_frame = (
            raw_frame
            if isinstance(raw_frame, int) and not isinstance(raw_frame, bool)
            else None
        )
        for _ in range(MAX_RUN_EXIT_DRAIN_POLLS):
            if self._env.should_stop():
                break
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            in_battle = bool(status.get("battle")) or bool(
                label_int(pokemon, "in_battle")
            )
            norm_text = _normalize_screen_text(status.get("screen_text"))
            escape_text_up = bool(_RUN_ESCAPED_TEXT_RE.search(norm_text))
            if not in_battle:
                if self._is_settled_overworld_after_run(status, pokemon):
                    return True
                if (
                    not self._has_gen1_box_or_control_labels(status, pokemon)
                    and not norm_text
                ):
                    return True
                self._env.sequence(
                    [{"type": "wait", "frames": RUN_EXIT_DRAIN_STEP_FRAMES}]
                )
            elif in_battle and (escape_text_up or dismiss_presses == 0):
                if (
                    dismiss_presses < MAX_RUN_DISMISS_PRESSES
                    and not self._env.two_option_menu_ready(pokemon)
                ):
                    self._env.press("A")
                    dismiss_presses += 1
                    self._env.sequence(
                        [{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}]
                    )
                else:
                    self._env.sequence(
                        [{"type": "wait", "frames": RUN_EXIT_DRAIN_STEP_FRAMES}]
                    )
            else:
                self._env.sequence(
                    [{"type": "wait", "frames": RUN_EXIT_DRAIN_STEP_FRAMES}]
                )
            next_state = self._env.state()
            next_frame_raw = next_state.get("frame")
            cur_frame = (
                next_frame_raw
                if isinstance(next_frame_raw, int)
                and not isinstance(next_frame_raw, bool)
                else None
            )
            if prev_frame is not None and cur_frame is not None and cur_frame == prev_frame:
                break
            prev_frame = cur_frame
        _st, final_status, final_pk = self._state_and_status()
        self.note_battle_wipe(final_status)
        return not bool(final_status.get("battle")) and not bool(
            label_int(final_pk, "in_battle")
        )

    def _drain_failed_run_turn(self) -> str:
        state, status, pokemon = self._wait_run_message_finish(_RUN_FAILED_TEXT_RE)
        if not status.get("battle"):
            return "ended"
        if not self._env.two_option_menu_ready(pokemon):
            self._press_battle("A")
        for _ in range(MAX_BATTLE_RESOLVE_POLLS):
            if self._env.should_stop():
                break
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            if not status.get("battle"):
                return "ended"
            norm_text = _normalize_screen_text(status.get("screen_text"))
            if _RUN_ESCAPED_TEXT_RE.search(norm_text):
                return "escaped"
            menu = status.get("menu")
            if (
                isinstance(menu, Mapping)
                and menu.get("kind") == "battle_action"
                and not _RUN_FAILED_TEXT_RE.search(norm_text)
            ):
                return "action_menu"
            if not battle_menu_labels_ready(pokemon) and not norm_text:
                return "action_menu"
            phase = self.battle_phase(state)
            dialogue = self._battle_message_box_up(pokemon)
            if phase in {"ended", "blackout"}:
                return "ended"
            if phase in {"faint_switch", "yes_no", "learn_move"}:
                return "choice"
            if (
                (
                    phase == "action_menu"
                    or (safari_battle_menu_open(pokemon) and phase == "safari_menu")
                )
                and not dialogue
                and not _RUN_FAILED_TEXT_RE.search(norm_text)
            ):
                return "action_menu"
            if dialogue or phase in {"text", "resolving", "intro"}:
                self._press_battle("A")
            else:
                self._env.sequence(
                    [{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}]
                )
        return "continue"

    def _select_gen1_run(self) -> str:
        for _ in range(MAX_BATTLE_MENU_POLLS):
            if self._env.should_stop():
                return "stop"
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            if not status.get("battle"):
                if status.get("battle_result") == 2:
                    self.run_confirmed = True
                return "ended"
            norm_text = _normalize_screen_text(status.get("screen_text"))
            if _RUN_ESCAPED_TEXT_RE.search(norm_text):
                return "escaped_text"
            phase = self.battle_phase(state)
            dialogue = self._battle_message_box_up(pokemon)
            if phase in {"ended", "blackout"}:
                return "ended"
            if phase in {"yes_no", "faint_switch", "learn_move"}:
                return "choice"
            if safari_battle_menu_open(pokemon) and not dialogue:
                if label_int(pokemon, "top_menu_x") != BATTLE_SAFARI_MENU_RIGHT_X:
                    self._press_battle("RIGHT")
                    continue
                if label_int(pokemon, "menu_state") != 1:
                    self._press_battle("DOWN")
                    continue
                self._press_battle("A", frames=30)
                return "selected"
            if (
                self.active_battle_mon_loaded(state)
                and not dialogue
                and (phase == "action_menu" or battle_action_menu_open(pokemon))
            ):
                if label_int(pokemon, "top_menu_x") != BATTLE_ACTION_MENU_RIGHT_X:
                    self._press_battle("RIGHT")
                    continue
                if label_int(pokemon, "menu_state") != 1:
                    self._press_battle("DOWN")
                    continue
                self._press_battle("A", frames=30)
                return "selected"
            if not dialogue and phase in (BATTLE_BACK_OUT_PHASES | {"move_select"}):
                self._press_battle("B")
                continue
            self._press_battle("A")
        return "timeout"

    def run_away(self) -> dict[str, Any]:
        state, status, pokemon = self._state_and_status()
        battle = status.get("battle")
        if not battle:
            return {"error": "not in battle"}
        if battle.get("kind") == "trainer" or is_trainer_battle(status, pokemon):
            return {"error": "cannot run from a trainer battle — fight with battle_move"}
        if self._env.two_option_menu_ready(pokemon) or self.battle_phase(state) == "yes_no":
            return {
                "status": "yes_no",
                "phase": "yes_no",
                "escaped": False,
                "battle_over": False,
            }
        before = status
        self.battle_wipe_seen = False
        self.run_confirmed = False
        self.last_enemy_hp = (
            battle.get("enemy_hp") if isinstance(battle.get("enemy_hp"), int) else None
        )
        self.note_battle_wipe(status)
        attempts = 0
        if _RUN_ESCAPED_TEXT_RE.search(_normalize_screen_text(status.get("screen_text"))):
            attempts = 1
            self._settle_run_escape_text()
        else:
            while attempts < 3 and self._env.status().get("battle"):
                if self._env.should_stop():
                    break
                attempts += 1
                cur_state, _cur_status, cur_pk = self._state_and_status()
                use_gen1_menu = gen1_rom_loaded(cur_state) and battle_menu_labels_ready(
                    cur_pk
                )
                stop_loop = False
                if use_gen1_menu:
                    sel = self._select_gen1_run()
                    if sel == "escaped_text":
                        self._settle_run_escape_text()
                        break
                    if sel in {"ended", "choice", "stop"}:
                        break
                    if sel != "selected":
                        continue
                else:
                    saw_escape_text = False
                    for button in ("B", "UP", "LEFT"):
                        mid = self._env.status()
                        self.note_battle_wipe(mid)
                        if not mid.get("battle"):
                            self.run_confirmed = True
                            break
                        if _RUN_ESCAPED_TEXT_RE.search(
                            _normalize_screen_text(mid.get("screen_text"))
                        ):
                            saw_escape_text = True
                            break
                        self._env.press(button)
                        self._env.sequence([{"type": "wait", "frames": 20}])
                    if saw_escape_text:
                        self._settle_run_escape_text()
                        break
                    if self.run_confirmed:
                        break
                    for button in ("DOWN", "RIGHT", "A"):
                        mid = self._env.status()
                        self.note_battle_wipe(mid)
                        if not mid.get("battle"):
                            self.run_confirmed = True
                            break
                        if _RUN_ESCAPED_TEXT_RE.search(
                            _normalize_screen_text(mid.get("screen_text"))
                        ):
                            saw_escape_text = True
                            break
                        self._env.press(button)
                        self._env.sequence([{"type": "wait", "frames": 30}])
                    if saw_escape_text:
                        self._settle_run_escape_text()
                        break
                    if self.run_confirmed:
                        break
                failed_escape = False
                for _ in range(10):
                    if self._env.should_stop():
                        stop_loop = True
                        break
                    mid = self._env.status()
                    self.note_battle_wipe(mid)
                    if not mid.get("battle"):
                        self.run_confirmed = True
                        break
                    norm_text = _normalize_screen_text(mid.get("screen_text"))
                    if _RUN_ESCAPED_TEXT_RE.search(norm_text):
                        self._settle_run_escape_text()
                        stop_loop = True
                        break
                    if _RUN_FAILED_TEXT_RE.search(norm_text):
                        failed_escape = True
                        failed_outcome = self._drain_failed_run_turn()
                        if failed_outcome == "escaped":
                            self._settle_run_escape_text()
                            stop_loop = True
                        elif failed_outcome in {"choice", "ended"}:
                            stop_loop = True
                        break
                    self._env.sequence([{"type": "wait", "frames": 15}])
                if self.run_confirmed or stop_loop:
                    break
                if failed_escape:
                    continue
                self._env.sequence([{"type": "wait", "frames": 180}])
                mid = self._env.status()
                self.note_battle_wipe(mid)
                if mid.get("battle"):
                    self._note_live_enemy_hp(mid)
                    norm_text = _normalize_screen_text(mid.get("screen_text"))
                    if _RUN_ESCAPED_TEXT_RE.search(norm_text):
                        self._settle_run_escape_text()
                        break
                    if _RUN_FAILED_TEXT_RE.search(norm_text):
                        failed_outcome = self._drain_failed_run_turn()
                        if failed_outcome == "escaped":
                            self._settle_run_escape_text()
                            break
                        if failed_outcome in {"choice", "ended"}:
                            break
        _after_state, after, after_pk = self._state_and_status()
        self.note_battle_wipe(after)
        if not after.get("battle"):
            if _RUN_ESCAPED_TEXT_RE.search(
                _normalize_screen_text(after.get("screen_text"))
            ):
                self.run_confirmed = True
                self._drain_run_exit_wait_only()
                _after_state, after, after_pk = self._state_and_status()
                self.note_battle_wipe(after)
            elif not self._is_settled_overworld_after_run(after, after_pk):
                if gen1_rom_loaded(_after_state) or self._has_gen1_box_or_control_labels(
                    after, after_pk
                ):
                    self._drain_run_exit_wait_only()
                else:
                    for _ in range(2):
                        _st, cur_after, cur_pk = self._state_and_status()
                        if self._env.two_option_menu_ready(cur_pk):
                            break
                        if self._is_settled_overworld_after_run(cur_after, cur_pk):
                            break
                        self._env.press("A")
                        self._env.sequence([{"type": "wait", "frames": 45}])
                _after_state, after, after_pk = self._state_and_status()
                self.note_battle_wipe(after)
        if after.get("battle"):
            return {"attempts": attempts, "escaped": False}
        outcome = self.battle_end_outcome(
            before,
            after,
            via_run=True,
            last_enemy_hp=self.last_enemy_hp,
            run_confirmed=self.run_confirmed,
        )
        return {
            "attempts": attempts,
            "escaped": outcome == "escaped",
            "outcome": outcome,
        }

    def _move_party_cursor(self, target_index: int) -> bool:
        for _ in range(MAX_BATTLE_PARTY_CURSOR_STEPS):
            if self._env.should_stop():
                return False
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            if not _is_battle_party_roster(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            ):
                return False
            cursor: int | None = None
            if isinstance(menu, Mapping) and menu.get("kind") == "party" and isinstance(menu.get("cursor"), int):
                cursor = menu["cursor"]
            if cursor is None:
                cursor = label_int(pokemon, "menu_state")
            if cursor == target_index:
                return True
            if cursor is None:
                return False
            self._press_battle("DOWN" if cursor < target_index else "UP", frames=15)
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
        if not _is_battle_party_roster(
            pokemon, menu, two_option_ready=self._env.two_option_menu_ready
        ):
            return False
        final_cursor = (
            menu["cursor"]
            if isinstance(menu, Mapping) and menu.get("kind") == "party" and isinstance(menu.get("cursor"), int)
            else label_int(pokemon, "menu_state")
        )
        return final_cursor == target_index

    def _flush_battle_semantic_turn(
        self,
        *,
        stop_on_item_or_party_reject: bool = False,
        initial_screen_text: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, str | None]:
        after_state = self._env.state()
        left_stale_menu = False
        initial_norm = _normalize_screen_text(initial_screen_text)
        saw_catch_text = bool(initial_norm and _CATCH_TEXT_RE.search(initial_norm))
        reject_text: str | None = (
            initial_screen_text
            if isinstance(initial_screen_text, str)
            and initial_norm
            and (_ITEM_REJECT_RE.search(initial_norm) or _SWITCH_REJECT_RE.search(initial_norm))
            else None
        )
        for _ in range(MAX_BATTLE_RESOLVE_POLLS):
            if self._env.should_stop():
                break
            after_state = self._env.state()
            after = after_state.get("status") or {}
            pokemon = after_state.get("pokemon") or {}
            menu = after.get("menu") if isinstance(after.get("menu"), Mapping) else None
            self.note_battle_wipe(after)
            self._note_live_enemy_hp(after)
            screen_text = after.get("screen_text")
            normalized_text = _normalize_screen_text(screen_text)
            if normalized_text:
                if _CATCH_TEXT_RE.search(normalized_text):
                    saw_catch_text = True
                if _NICKNAME_PROMPT_RE.search(normalized_text):
                    saw_catch_text = True
                    break
                if reject_text is None and (
                    _ITEM_REJECT_RE.search(normalized_text)
                    or _SWITCH_REJECT_RE.search(normalized_text)
                ):
                    reject_text = str(screen_text)
            phase = self.battle_phase(after_state)
            dialogue = self._battle_message_box_up(pokemon)
            party_wiped = party_all_fainted(after)
            if phase in {"ended", "blackout"} or (not after.get("battle") and not label_int(pokemon, "in_battle")):
                break
            if phase in BATTLE_CHOICE_PHASES:
                break
            if phase == "action_menu" and not dialogue:
                break
            live_backout_menu = isinstance(menu, Mapping) and menu.get("kind") in {"bag", "party"}
            if dialogue and not live_backout_menu:
                left_stale_menu = True
                self._press_battle("A")
                continue
            if phase in BATTLE_BACK_OUT_PHASES:
                if stop_on_item_or_party_reject and reject_text is not None:
                    break
                if left_stale_menu:
                    break
                self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            left_stale_menu = True
            if dialogue or party_wiped or phase in {"text", "resolving", "intro"}:
                self._press_battle("A")
                continue
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
        after = after_state.get("status") or {}
        self.note_battle_wipe(after)
        self._note_live_enemy_hp(after)
        return after_state, after, saw_catch_text, reject_text

    def _switch_result(
        self,
        *,
        ok: bool,
        party_slot: int,
        switched_to: str | None,
        state: Mapping[str, Any],
        error: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") if isinstance(status.get("battle"), Mapping) else None
        mine = active_battle_mon(status)
        active_name = None
        if isinstance(mine, Mapping):
            raw_species = mine.get("species")
            if isinstance(raw_species, str) and raw_species:
                active_name = raw_species
        battle_ended = not bool(battle) and not bool(label_int(pokemon, "in_battle"))
        result: dict[str, Any] = {
            "ok": ok,
            "party_slot": party_slot,
            "switched_to": switched_to if ok else None,
            "active_pokemon": active_name,
            "phase": self.battle_phase(state),
            "screen_text": status.get("screen_text"),
            "battle_ended": battle_ended,
        }
        if error is not None:
            result["error"] = error
        return result

    def _is_optional_battle_party_menu_state(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
        menu: Mapping[str, Any] | None,
        phase: str,
    ) -> bool:
        if phase in BATTLE_CHOICE_PHASES:
            return False
        action_menu_live = (
            not self._battle_message_box_up(pokemon)
            or (isinstance(menu, Mapping) and menu.get("kind") == "battle_action")
        )
        if phase == "action_menu" and action_menu_live:
            return False
        norm_text = _normalize_screen_text(status.get("screen_text"))
        if norm_text and _SWITCH_REJECT_RE.search(norm_text):
            return True
        if "menu" in status:
            if isinstance(menu, Mapping) and menu:
                if menu.get("kind") == "party":
                    return True
                items = menu.get("items")
                if isinstance(items, list) and any(
                    isinstance(item, str) and item.strip().upper() == "SWITCH"
                    for item in items
                ):
                    return True
            return False
        if self._battle_message_box_up(pokemon):
            return False
        return (
            _is_battle_party_roster(
                pokemon, None, two_option_ready=self._env.two_option_menu_ready
            )
            or _battle_party_switch_submenu_index(pokemon, None) is not None
        )

    def _cancel_optional_battle_party_menu(
        self,
        *,
        party_slot: int,
        active_slot: int,
        fallback_name: str,
    ) -> dict[str, Any]:
        self.battle_wipe_seen = False
        self.run_confirmed = False
        init_state = self._env.state()
        init_status = init_state.get("status") or {}
        self._note_live_enemy_hp(init_status)
        self.note_battle_wipe(init_status)

        b_presses = 0
        while b_presses < MAX_PARTY_CANCEL_B_PRESSES:
            if self._env.should_stop():
                return self._switch_result(
                    ok=False,
                    party_slot=party_slot,
                    switched_to=None,
                    state=self._env.state(),
                    error="stopped",
                )
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            phase = self.battle_phase(state)
            if not self._is_strictly_in_battle(status, pokemon) or phase in {
                "ended",
                "blackout",
            }:
                break
            mine = active_battle_mon(status)
            my_hp = mine.get("hp") if isinstance(mine, Mapping) else None
            if not isinstance(my_hp, int) or my_hp <= 0:
                break
            menu = (
                status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            )
            if not self._is_optional_battle_party_menu_state(
                status, pokemon, menu, phase
            ):
                break
            self._press_battle("B")
            b_presses += 1

        a_presses = 0
        static_polls = 0
        prev_snapshot: tuple[Any, ...] | None = None
        for _ in range(MAX_PARTY_CANCEL_SETTLE_POLLS):
            if self._env.should_stop():
                break
            state, status, pokemon = self._state_and_status()
            self.note_battle_wipe(status)
            self._note_live_enemy_hp(status)
            phase = self.battle_phase(state)
            if not self._is_strictly_in_battle(status, pokemon) or phase in {
                "ended",
                "blackout",
            }:
                break
            menu = (
                status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            )
            if self._is_optional_battle_party_menu_state(status, pokemon, menu, phase):
                mine = active_battle_mon(status)
                my_hp = mine.get("hp") if isinstance(mine, Mapping) else None
                if (
                    b_presses < MAX_PARTY_CANCEL_B_PRESSES
                    and isinstance(my_hp, int)
                    and my_hp > 0
                ):
                    self._press_battle("B")
                    b_presses += 1
                    prev_snapshot = None
                    static_polls = 0
                    continue
                break
            dialogue = self._battle_message_box_up(pokemon)
            action_menu_live = (
                not dialogue
                or (isinstance(menu, Mapping) and menu.get("kind") == "battle_action")
            )
            if phase == "action_menu" and action_menu_live:
                break
            if phase in BATTLE_CHOICE_PHASES:
                break
            raw_text = status.get("screen_text")
            text = raw_text if isinstance(raw_text, str) else ""
            if (
                "▼" in text
                and not self._is_corroborated_battle_menu(state, status, pokemon)
                and a_presses < MAX_PARTY_CANCEL_A_PRESSES
            ):
                self._press_battle("A")
                a_presses += 1
                prev_snapshot = None
                static_polls = 0
                continue
            raw_battle = status.get("battle")
            battle: Mapping[str, Any] = raw_battle if isinstance(raw_battle, Mapping) else {}
            snapshot = (
                phase,
                text,
                label_int(pokemon, "top_menu_y"),
                label_int(pokemon, "top_menu_x"),
                battle.get("enemy_species"),
                battle.get("enemy_hp"),
            )
            if prev_snapshot == snapshot:
                static_polls += 1
                if static_polls >= MAX_PARTY_CANCEL_STATIC_POLLS:
                    break
            else:
                prev_snapshot = snapshot
                static_polls = 0
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])

        after_state, after_status, after_pk = self._state_and_status()
        if (
            self._env.eval_mode()
            and not self._is_strictly_in_battle(after_status, after_pk)
            and not self._is_settled_overworld_after_run(after_status, after_pk)
        ):
            self._drain_run_exit_wait_only()
            after_state, after_status, after_pk = self._state_and_status()
        self.note_battle_wipe(after_status)
        self._note_live_enemy_hp(after_status)
        after_phase = self.battle_phase(after_state)
        after_menu = (
            after_status.get("menu")
            if isinstance(after_status.get("menu"), Mapping)
            else None
        )
        if self._is_strictly_in_battle(
            after_status, after_pk
        ) and self._is_optional_battle_party_menu_state(
            after_status, after_pk, after_menu, after_phase
        ):
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=after_state,
                error="could not cancel battle party menu",
            )
        result = self._switch_result(
            ok=True,
            party_slot=party_slot,
            switched_to=None,
            state=after_state,
        )
        result["switched"] = False
        result["kept_active"] = True
        result["via"] = "cancel_party_menu"
        result["active_slot"] = active_slot
        result["active_name"] = str(result.get("active_pokemon") or fallback_name)
        return result

    def battle_switch(self, party_slot: int) -> dict[str, Any]:
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") if isinstance(status.get("battle"), Mapping) else None
        in_battle = bool(battle) or bool(label_int(pokemon, "in_battle"))
        if isinstance(party_slot, bool) or not isinstance(party_slot, int):
            try:
                if isinstance(party_slot, bool):
                    raise ValueError("bool")
                party_slot = int(party_slot)
            except (TypeError, ValueError):
                return self._switch_result(
                    ok=False,
                    party_slot=0,
                    switched_to=None,
                    state=state,
                    error="party_slot must be an integer between 1 and 6",
                )
        if not in_battle:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error="not in battle",
            )
        if not gen1_rom_loaded(state) or not battle_menu_labels_ready(pokemon):
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error="battle_switch requires a Gen 1 ROM with battle menu labels",
            )
        party = real_party(status)
        party_count = len(party)
        if party_slot < 1 or party_slot > 6 or party_slot > party_count:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error=f"invalid party_slot {party_slot} (party has {party_count} Pokemon)",
            )
        target_mon = party[party_slot - 1]
        target_name = str(target_mon.get("nickname") or target_mon.get("species") or f"slot {party_slot}")
        if (target_mon.get("hp") or 0) <= 0:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error=f"slot {party_slot} ({target_name}) has fainted",
            )

        initial_phase = self.battle_phase(state)
        if initial_phase in {"safari_menu", "learn_move"}:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error=f"cannot switch during {initial_phase}",
            )
        if initial_phase == "yes_no" and not _is_switch_yes_no(status, pokemon):
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error="unexpected yes_no prompt in battle",
            )
        mine = active_battle_mon(status)
        my_hp = mine.get("hp") if isinstance(mine, Mapping) else None
        current_slot = active_party_slot(status, pokemon)
        initial_menu = (
            status.get("menu") if isinstance(status.get("menu"), Mapping) else None
        )
        if (
            initial_phase != "faint_switch"
            and current_slot == party_slot
            and (my_hp is None or my_hp > 0)
        ):
            if (
                isinstance(my_hp, int)
                and my_hp > 0
                and self._is_optional_battle_party_menu_state(
                    status, pokemon, initial_menu, initial_phase
                )
            ):
                return self._cancel_optional_battle_party_menu(
                    party_slot=party_slot,
                    active_slot=party_slot,
                    fallback_name=str(target_mon.get("species") or target_name),
                )
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=state,
                error=f"slot {party_slot} ({target_name}) is already the active Pokemon",
            )

        self.battle_wipe_seen = False
        self.run_confirmed = False
        self._note_live_enemy_hp(status)
        self.note_battle_wipe(status)

        opened_party = False
        for _ in range(MAX_BATTLE_MENU_POLLS):
            if self._env.should_stop():
                return self._switch_result(
                    ok=False,
                    party_slot=party_slot,
                    switched_to=None,
                    state=self._env.state(),
                    error="stopped",
                )
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            phase = self.battle_phase(state)
            if phase in {"ended", "blackout"}:
                return self._switch_result(
                    ok=False,
                    party_slot=party_slot,
                    switched_to=None,
                    state=state,
                    error="battle ended before switching",
                )
            if _is_battle_party_roster(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            ):
                opened_party = True
                break
            if _battle_party_switch_submenu_index(pokemon, menu) is not None:
                self._press_battle("B")
                continue
            if phase == "yes_no":
                if _is_switch_yes_no(status, pokemon):
                    if label_int(pokemon, "menu_state") == 1:
                        self._press_battle("UP")
                    else:
                        self._press_battle("A")
                    continue
                return self._switch_result(
                    ok=False,
                    party_slot=party_slot,
                    switched_to=None,
                    state=state,
                    error="unexpected yes_no prompt in battle",
                )
            if phase in {"safari_menu", "learn_move"}:
                return self._switch_result(
                    ok=False,
                    party_slot=party_slot,
                    switched_to=None,
                    state=state,
                    error=f"cannot switch during {phase}",
                )
            loaded = self.active_battle_mon_loaded(state)
            dialogue = self._battle_message_box_up(pokemon)
            if loaded and not dialogue and phase in {"move_select", "item_menu"}:
                self._press_battle("B")
                continue
            if (
                loaded
                and not dialogue
                and (phase == "action_menu" or battle_action_menu_open(pokemon))
            ):
                if label_int(pokemon, "top_menu_x") != BATTLE_ACTION_MENU_RIGHT_X:
                    self._press_battle("RIGHT")
                    continue
                if label_int(pokemon, "menu_state") != 0:
                    self._press_battle("UP")
                    continue
                self._press_battle("A")
                continue
            self._press_battle("A")

        if not opened_party:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=self._env.state(),
                error="party menu did not open",
            )

        target_index = party_slot - 1
        if not self._move_party_cursor(target_index):
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=self._env.state(),
                error=f"could not move party cursor to slot {party_slot}",
            )

        self._press_battle("A")
        switch_committed = False
        reject_error: str | None = None
        for _ in range(MAX_BATTLE_PARTY_CURSOR_STEPS):
            if self._env.should_stop():
                break
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            screen_text = status.get("screen_text")
            normalized_text = _normalize_screen_text(screen_text)
            if normalized_text and _SWITCH_REJECT_RE.search(normalized_text):
                reject_error = str(screen_text)
                break
            switch_idx = _battle_party_switch_submenu_index(pokemon, menu)
            if switch_idx is not None:
                sub_cursor = (
                    menu["cursor"]
                    if isinstance(menu, Mapping) and isinstance(menu.get("cursor"), int)
                    else label_int(pokemon, "menu_state")
                )
                if sub_cursor == switch_idx or sub_cursor is None:
                    self._press_battle("A")
                    switch_committed = True
                    break
                self._press_battle("DOWN" if sub_cursor < switch_idx else "UP", frames=15)
                continue
            if not _is_battle_party_roster(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            ):
                switch_committed = True
                break
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])

        if reject_error is not None or not switch_committed:
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=self._env.state(),
                error=reject_error or "switch confirmation did not complete",
            )

        after_state, _after_status, _saw_catch, flush_reject = self._flush_battle_semantic_turn(
            stop_on_item_or_party_reject=True,
        )
        flush_reject_norm = _normalize_screen_text(flush_reject)
        if flush_reject is not None and _SWITCH_REJECT_RE.search(flush_reject_norm):
            return self._switch_result(
                ok=False,
                party_slot=party_slot,
                switched_to=None,
                state=after_state,
                error=flush_reject,
            )
        return self._switch_result(
            ok=True,
            party_slot=party_slot,
            switched_to=str(target_mon.get("species") or target_name),
            state=after_state,
        )

    def _use_item_result(
        self,
        *,
        ok: bool,
        item: str,
        target_slot: int | None,
        bag_qty_before: int,
        bag_qty_after: int,
        caught: bool,
        state: Mapping[str, Any],
        error: str | None = None,
    ) -> dict[str, Any]:
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") if isinstance(status.get("battle"), Mapping) else None
        battle_ended = not bool(battle) and not bool(label_int(pokemon, "in_battle"))
        result: dict[str, Any] = {
            "ok": ok,
            "item": item,
            "target_slot": target_slot,
            "bag_qty_before": bag_qty_before,
            "bag_qty_after": bag_qty_after,
            "caught": caught,
            "battle_ended": battle_ended,
            "screen_text": status.get("screen_text"),
            "phase": self.battle_phase(state),
        }
        if error is not None:
            result["error"] = error
        return result

    def _back_out_to_action_menu(self, max_presses: int = 4) -> None:
        for _ in range(max_presses):
            if self._env.should_stop():
                return
            state = self._env.state()
            pokemon = state.get("pokemon") or {}
            phase = self.battle_phase(state)
            if phase in {"ended", "blackout"}:
                return
            if phase == "action_menu" and not self._battle_message_box_up(pokemon):
                return
            if phase in {"party_menu", "item_menu", "move_select"}:
                self._press_battle("B")
                continue
            status = state.get("status") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            if isinstance(menu, Mapping) and menu.get("kind") in {"party", "bag", "move_list"}:
                self._press_battle("B")
                continue
            return

    def battle_use_item(
        self, item_name: str, target_slot: int | None = None
    ) -> dict[str, Any]:
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") if isinstance(status.get("battle"), Mapping) else None
        in_battle = bool(battle) or bool(label_int(pokemon, "in_battle"))
        cleaned_name = item_name.strip() if isinstance(item_name, str) else ""
        if not in_battle:
            return self._use_item_result(
                ok=False,
                item=cleaned_name,
                target_slot=target_slot,
                bag_qty_before=0,
                bag_qty_after=0,
                caught=False,
                state=state,
                error="not in battle",
            )
        if not gen1_rom_loaded(state) or not battle_menu_labels_ready(pokemon):
            return self._use_item_result(
                ok=False,
                item=cleaned_name,
                target_slot=target_slot,
                bag_qty_before=0,
                bag_qty_after=0,
                caught=False,
                state=state,
                error="battle_use_item requires a Gen 1 ROM with battle menu labels",
            )
        if not cleaned_name:
            return self._use_item_result(
                ok=False,
                item="",
                target_slot=target_slot,
                bag_qty_before=0,
                bag_qty_after=0,
                caught=False,
                state=state,
                error="item_name must be a non-empty string",
            )

        parsed_target: int | None = None
        if target_slot is not None:
            if isinstance(target_slot, bool):
                return self._use_item_result(
                    ok=False,
                    item=cleaned_name,
                    target_slot=None,
                    bag_qty_before=0,
                    bag_qty_after=0,
                    caught=False,
                    state=state,
                    error="target_slot must be an integer between 1 and 6",
                )
            try:
                parsed_target = int(target_slot)
            except (TypeError, ValueError):
                return self._use_item_result(
                    ok=False,
                    item=cleaned_name,
                    target_slot=None,
                    bag_qty_before=0,
                    bag_qty_after=0,
                    caught=False,
                    state=state,
                    error="target_slot must be an integer between 1 and 6",
                )

        raw_bag = status.get("bag")
        bag: list[Any] = raw_bag if isinstance(raw_bag, list) else []
        found = find_bag_item(bag, cleaned_name)
        if found is None:
            available = [
                str(entry.get("name"))
                for entry in bag
                if isinstance(entry, dict)
                and entry.get("name")
                and (entry.get("quantity") or 0) > 0
            ]
            avail_text = ", ".join(available) if available else "empty"
            return self._use_item_result(
                ok=False,
                item=cleaned_name,
                target_slot=parsed_target,
                bag_qty_before=0,
                bag_qty_after=0,
                caught=False,
                state=state,
                error=f"item '{cleaned_name}' not in bag (available: {avail_text})",
            )

        bag_slot_index, bag_entry = found
        canonical_name = str(bag_entry.get("name") or cleaned_name)
        item_id = bag_entry.get("id")
        bag_qty_before = int(bag_entry.get("quantity") or 0)
        is_ball = is_poke_ball_item(canonical_name, item_id)

        if is_ball and is_trainer_battle(status, pokemon):
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_qty_before,
                caught=False,
                state=state,
                error=f"cannot use {canonical_name} in a trainer battle",
            )

        party = real_party(status)
        party_count = len(party)
        if parsed_target is not None:
            if parsed_target < 1 or parsed_target > 6 or (party_count > 0 and parsed_target > party_count):
                return self._use_item_result(
                    ok=False,
                    item=canonical_name,
                    target_slot=parsed_target,
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_qty_before,
                    caught=False,
                    state=state,
                    error=f"invalid target_slot {parsed_target} (party has {party_count} Pokemon)",
                )

        initial_phase = self.battle_phase(state)
        if initial_phase in BATTLE_CHOICE_PHASES:
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_qty_before,
                caught=False,
                state=state,
                error=f"cannot use item during {initial_phase}",
            )

        pokedex_before = status.get("pokedex_owned")
        party_count_before = party_count
        self.battle_wipe_seen = False
        self.run_confirmed = False
        self._note_live_enemy_hp(status)
        self.note_battle_wipe(status)

        opened_item_menu = False
        for _ in range(MAX_BATTLE_MENU_POLLS):
            if self._env.should_stop():
                now = self._env.state()
                return self._use_item_result(
                    ok=False,
                    item=canonical_name,
                    target_slot=parsed_target,
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                    caught=False,
                    state=now,
                    error="stopped",
                )
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            phase = self.battle_phase(state)
            if phase in {"ended", "blackout"}:
                return self._use_item_result(
                    ok=False,
                    item=canonical_name,
                    target_slot=parsed_target,
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(status, canonical_name, item_id),
                    caught=False,
                    state=state,
                    error="battle ended before opening item menu",
                )
            if _is_battle_item_list(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            ):
                opened_item_menu = True
                break
            if phase in BATTLE_CHOICE_PHASES:
                return self._use_item_result(
                    ok=False,
                    item=canonical_name,
                    target_slot=parsed_target,
                    bag_qty_before=bag_qty_before,
                    bag_qty_after=bag_item_quantity(status, canonical_name, item_id),
                    caught=False,
                    state=state,
                    error=f"cannot use item during {phase}",
                )
            loaded = self.active_battle_mon_loaded(state)
            dialogue = self._battle_message_box_up(pokemon)
            if loaded and not dialogue and phase in {"move_select", "party_menu"}:
                self._press_battle("B")
                continue
            if (
                loaded
                and not dialogue
                and (phase == "action_menu" or battle_action_menu_open(pokemon))
            ):
                if label_int(pokemon, "top_menu_x") == BATTLE_ACTION_MENU_RIGHT_X:
                    self._press_battle("LEFT")
                    continue
                if label_int(pokemon, "menu_state") != 1:
                    self._press_battle("DOWN")
                    continue
                self._press_battle("A")
                continue
            self._press_battle("A")

        if not opened_item_menu:
            now = self._env.state()
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                caught=False,
                state=now,
                error="battle item menu did not open",
            )

        selected_item = False
        scan_dir = "DOWN"
        for _ in range(MAX_BATTLE_ITEM_SCROLL_STEPS):
            if self._env.should_stop():
                break
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            if not _is_battle_item_list(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            ):
                break
            raw_scroll = (
                menu.get("scroll_offset")
                if isinstance(menu, Mapping) and isinstance(menu.get("scroll_offset"), int)
                else label_int(pokemon, "list_scroll_offset")
            )
            scroll_offset = raw_scroll if isinstance(raw_scroll, int) else 0
            raw_cursor = (
                menu.get("cursor")
                if isinstance(menu, Mapping) and isinstance(menu.get("cursor"), int)
                else label_int(pokemon, "menu_state")
            )
            cursor = raw_cursor if isinstance(raw_cursor, int) else 0
            current_idx = scroll_offset + cursor

            raw_selected = menu.get("selected") if isinstance(menu, Mapping) else None
            selected_label: str = raw_selected if isinstance(raw_selected, str) else ""
            if selected_label.strip():
                if _menu_item_matches(selected_label, canonical_name):
                    self._press_battle("A")
                    selected_item = True
                    break
                raw_items = menu.get("items") if isinstance(menu, Mapping) else None
                visible_items: list[Any] = raw_items if isinstance(raw_items, list) else []
                visible_match = next(
                    (
                        idx
                        for idx, label in enumerate(visible_items)
                        if isinstance(label, str) and _menu_item_matches(label, canonical_name)
                    ),
                    None,
                )
                if visible_match is not None:
                    self._press_battle("DOWN" if cursor < visible_match else "UP", frames=15)
                    continue
                if current_idx < bag_slot_index:
                    self._press_battle("DOWN", frames=15)
                elif current_idx > bag_slot_index:
                    self._press_battle("UP", frames=15)
                else:
                    if normalize_item_name(selected_label) == "cancel":
                        scan_dir = "UP"
                    self._press_battle(scan_dir, frames=15)
                continue

            if current_idx == bag_slot_index:
                self._press_battle("A")
                selected_item = True
                break
            self._press_battle("DOWN" if current_idx < bag_slot_index else "UP", frames=15)

        if not selected_item:
            self._back_out_to_action_menu()
            now = self._env.state()
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                caught=False,
                state=now,
                error=f"could not highlight '{canonical_name}' in battle bag",
            )

        item_committed = False
        saw_catch_early = False
        early_reject: str | None = None
        for _ in range(MAX_BATTLE_ITEM_CONFIRM_POLLS):
            if self._env.should_stop():
                break
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            menu = status.get("menu") if isinstance(status.get("menu"), Mapping) else None
            phase = self.battle_phase(state)
            screen_text = status.get("screen_text")
            normalized_text = _normalize_screen_text(screen_text)
            if normalized_text:
                if _CATCH_TEXT_RE.search(normalized_text):
                    saw_catch_early = True
                if _ITEM_REJECT_RE.search(normalized_text):
                    early_reject = str(screen_text)

            use_idx = _battle_bag_use_submenu_index(menu)
            if use_idx is not None:
                sub_cursor = (
                    menu["cursor"]
                    if isinstance(menu, Mapping) and isinstance(menu.get("cursor"), int)
                    else label_int(pokemon, "menu_state")
                )
                if sub_cursor == use_idx or sub_cursor is None:
                    self._press_battle("A")
                else:
                    self._press_battle("DOWN" if sub_cursor < use_idx else "UP", frames=15)
                continue

            dialogue = self._battle_message_box_up(pokemon)
            party_roster_live = _is_battle_party_roster(
                pokemon, menu, two_option_ready=self._env.two_option_menu_ready
            )
            if party_roster_live or (
                not dialogue and phase in {"party_menu", "faint_switch"}
            ):
                if parsed_target is None:
                    self._back_out_to_action_menu()
                    now = self._env.state()
                    return self._use_item_result(
                        ok=False,
                        item=canonical_name,
                        target_slot=None,
                        bag_qty_before=bag_qty_before,
                        bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                        caught=False,
                        state=now,
                        error=f"{canonical_name} requires target_slot (1-{party_count or 6})",
                    )
                if not self._move_party_cursor(parsed_target - 1):
                    self._back_out_to_action_menu()
                    now = self._env.state()
                    return self._use_item_result(
                        ok=False,
                        item=canonical_name,
                        target_slot=parsed_target,
                        bag_qty_before=bag_qty_before,
                        bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                        caught=False,
                        state=now,
                        error=f"could not move party cursor to target_slot {parsed_target}",
                    )
                self._press_battle("A")
                item_committed = True
                break

            if (
                dialogue
                or not _is_battle_item_list(
                    pokemon, menu, two_option_ready=self._env.two_option_menu_ready
                )
                or bag_item_quantity(status, canonical_name, item_id) < bag_qty_before
            ):
                item_committed = True
                break
            if early_reject is not None:
                break
            self._env.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])

        if not item_committed:
            self._back_out_to_action_menu()
            now = self._env.state()
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_item_quantity(now.get("status") or {}, canonical_name, item_id),
                caught=False,
                state=now,
                error=early_reject or f"{canonical_name} could not be used",
            )

        after_state, after_status, saw_catch_flush, flush_reject = self._flush_battle_semantic_turn(
            stop_on_item_or_party_reject=True,
            initial_screen_text=early_reject,
        )
        after_state, after_status = self._settle_battle_item_post_state(
            after_state, after_status
        )
        bag_qty_after = bag_item_quantity(after_status, canonical_name, item_id)
        item_consumed = bag_qty_after < bag_qty_before
        party_count_after = len(real_party(after_status))
        pokedex_after = after_status.get("pokedex_owned")
        caught = is_ball and (
            saw_catch_early
            or saw_catch_flush
            or party_count_after > party_count_before
            or (
                isinstance(pokedex_before, int)
                and isinstance(pokedex_after, int)
                and pokedex_after > pokedex_before
            )
        )
        reject_msg = flush_reject or early_reject
        if reject_msg is not None and not item_consumed and not caught:
            self._back_out_to_action_menu()
            after_state = self._env.state()
            after_status = after_state.get("status") or {}
            bag_qty_after = bag_item_quantity(after_status, canonical_name, item_id)
            return self._use_item_result(
                ok=False,
                item=canonical_name,
                target_slot=parsed_target,
                bag_qty_before=bag_qty_before,
                bag_qty_after=bag_qty_after,
                caught=False,
                state=after_state,
                error=reject_msg,
            )

        return self._use_item_result(
            ok=True,
            item=canonical_name,
            target_slot=parsed_target,
            bag_qty_before=bag_qty_before,
            bag_qty_after=bag_qty_after,
            caught=caught,
            state=after_state,
        )
