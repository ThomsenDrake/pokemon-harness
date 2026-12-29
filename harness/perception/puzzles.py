"""Fair, locally-observable Gen 1 puzzle state extraction and formatting."""
from __future__ import annotations

from typing import Any, Mapping

VERMILION_GYM_MAP_ID = 92
EVENT_2ND_LOCK_OPENED = 352
EVENT_1ST_LOCK_OPENED = 353
EVENT_IN_SAFARI_ZONE = 591
EVENT_MANSION_SWITCH_ON = 632

SAFARI_ZONE_MAPS: frozenset[int] = frozenset(
    {217, 218, 219, 220, 221, 222, 223, 224, 225}
)
CINNABAR_MANSION_MAPS: frozenset[int] = frozenset({165, 214, 215, 216})

SPRITE_BOULDER = 0x3F
BIT_STRENGTH_ACTIVE = 0
CARD_KEY_ITEM_ID = 0x30

SILPH_CO_FLOORS: dict[int, tuple[str, tuple[int, ...]]] = {
    181: ("1F", ()),
    207: ("2F", (1789, 1790)),
    208: ("3F", (1800, 1801)),
    209: ("4F", (1816, 1817)),
    210: ("5F", (1832, 1833, 1834)),
    211: ("6F", (1855,)),
    212: ("7F", (1868, 1869, 1870)),
    213: ("8F", (1880,)),
    233: ("9F", (1896, 1897, 1898, 1899)),
    234: ("10F", (1912,)),
    235: ("11F", (1928,)),
    236: ("Elevator", ()),
}


def _parse_event_bits(status: Mapping[str, Any]) -> int | None:
    if "event_bits" not in status:
        return None
    raw = status.get("event_bits")
    if not isinstance(raw, str):
        return None
    try:
        return int.from_bytes(bytes.fromhex(raw), "little")
    except ValueError:
        return None


def _bit_set(bits: int, index: int) -> bool:
    return bool(bits & (1 << index))


def _has_card_key(status: Mapping[str, Any]) -> bool | None:
    bag = status.get("bag")
    if isinstance(bag, list):
        for item in bag:
            if not isinstance(item, Mapping):
                continue
            if item.get("id") == CARD_KEY_ITEM_ID:
                return True
            name = item.get("name")
            if isinstance(name, str) and name.strip().lower() == "card key":
                return True
    key_items = status.get("key_items")
    if isinstance(key_items, list):
        for entry in key_items:
            if isinstance(entry, str) and entry.strip().lower() == "card key":
                return True
    if status.get("bag_readable") is False:
        return None
    return False


def _visible_boulders(status: Mapping[str, Any]) -> list[tuple[int, int]]:
    raw = status.get("objects")
    if not isinstance(raw, list):
        return []
    coords: set[tuple[int, int]] = set()
    for obj in raw:
        if not isinstance(obj, Mapping):
            continue
        x, y = obj.get("x"), obj.get("y")
        if not (isinstance(x, int) and isinstance(y, int)):
            continue
        sprite_id = obj.get("sprite_id")
        sprite_name = obj.get("sprite_name")
        is_boulder = sprite_id == SPRITE_BOULDER or (
            isinstance(sprite_name, str) and sprite_name.strip().lower() == "boulder"
        )
        if is_boulder:
            coords.add((x, y))
    return sorted(coords, key=lambda tile: (tile[1], tile[0]))


def _strength_active(
    status: Mapping[str, Any], pokemon: Mapping[str, Any]
) -> bool | None:
    explicit = status.get("strength_active")
    if isinstance(explicit, bool):
        return explicit
    flags1 = pokemon.get("status_flags1")
    if isinstance(flags1, int) and not isinstance(flags1, bool):
        return bool(flags1 & (1 << BIT_STRENGTH_ACTIVE))
    return None


def extract_puzzle_state(
    state: Mapping[str, Any] | None,
    status: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    state_map = state if isinstance(state, Mapping) else {}
    raw_status = status if isinstance(status, Mapping) else state_map.get("status")
    live_status: Mapping[str, Any] = (
        raw_status if isinstance(raw_status, Mapping) else {}
    )
    raw_pokemon = state_map.get("pokemon")
    pokemon: Mapping[str, Any] = (
        raw_pokemon if isinstance(raw_pokemon, Mapping) else {}
    )

    if live_status.get("game_started") is False:
        return None

    map_id = live_status.get("map_id")
    if not isinstance(map_id, int):
        fallback_map = pokemon.get("map_id")
        map_id = fallback_map if isinstance(fallback_map, int) else None

    bits = _parse_event_bits(live_status)
    puzzle: dict[str, Any] = {}

    safari_active = (
        isinstance(map_id, int) and map_id in SAFARI_ZONE_MAPS
    ) or (bits is not None and _bit_set(bits, EVENT_IN_SAFARI_ZONE))
    if safari_active:
        raw_steps = live_status.get("safari_steps")
        steps = (
            raw_steps
            if isinstance(raw_steps, int) and not isinstance(raw_steps, bool)
            else None
        )
        raw_balls = live_status.get("safari_balls")
        if not (isinstance(raw_balls, int) and not isinstance(raw_balls, bool)):
            raw_balls = pokemon.get("safari_balls")
        balls = (
            raw_balls
            if isinstance(raw_balls, int) and not isinstance(raw_balls, bool)
            else None
        )
        if steps is not None or balls is not None:
            puzzle["safari"] = {
                "steps_remaining": steps,
                "safari_balls": balls,
            }

    if map_id == VERMILION_GYM_MAP_ID and bits is not None:
        first_open = _bit_set(bits, EVENT_1ST_LOCK_OPENED)
        second_open = _bit_set(bits, EVENT_2ND_LOCK_OPENED)
        locks_opened = 2 if (first_open and second_open) else (1 if (first_open or second_open) else 0)
        puzzle["vermilion_gym"] = {
            "locks_opened": locks_opened,
            "total_locks": 2,
            "barrier_open": locks_opened == 2,
        }

    if isinstance(map_id, int) and map_id in CINNABAR_MANSION_MAPS and bits is not None:
        switch_on = _bit_set(bits, EVENT_MANSION_SWITCH_ON)
        puzzle["cinnabar_mansion"] = {
            "switch_on": switch_on,
            "gates": "toggled" if switch_on else "default",
        }

    boulders = _visible_boulders(live_status)
    if boulders:
        puzzle["boulders"] = {
            "boulders": [[bx, by] for bx, by in boulders],
            "strength_active": _strength_active(live_status, pokemon),
        }

    if isinstance(map_id, int) and map_id in SILPH_CO_FLOORS:
        floor, floor_door_flags = SILPH_CO_FLOORS[map_id]
        silph: dict[str, Any] = {
            "floor": floor,
            "has_card_key": _has_card_key(live_status),
        }
        if floor_door_flags and bits is not None:
            silph["unlocked_doors"] = sum(
                1 for flag in floor_door_flags if _bit_set(bits, flag)
            )
            silph["total_doors"] = len(floor_door_flags)
        puzzle["silph_co"] = silph

    return puzzle or None


def format_puzzle_state(puzzle: Mapping[str, Any] | None) -> str | None:
    if not isinstance(puzzle, Mapping) or not puzzle:
        return None
    parts: list[str] = []

    safari = puzzle.get("safari")
    if isinstance(safari, Mapping):
        safari_bits: list[str] = []
        steps = safari.get("steps_remaining")
        if isinstance(steps, int):
            safari_bits.append(f"{steps} steps remaining")
        balls = safari.get("safari_balls")
        if isinstance(balls, int):
            safari_bits.append(f"{balls} Safari Balls")
        if safari_bits:
            parts.append("Safari Zone: " + ", ".join(safari_bits))

    vermilion = puzzle.get("vermilion_gym")
    if isinstance(vermilion, Mapping):
        opened = vermilion.get("locks_opened")
        total = vermilion.get("total_locks", 2)
        if isinstance(opened, int) and isinstance(total, int):
            suffix = " (barrier open)" if vermilion.get("barrier_open") else ""
            parts.append(f"Vermilion Gym: locks opened {opened}/{total}{suffix}")

    mansion = puzzle.get("cinnabar_mansion")
    if isinstance(mansion, Mapping):
        switch_on = bool(mansion.get("switch_on"))
        state_label = "ON (gates toggled)" if switch_on else "OFF (gates default)"
        parts.append(f"Pokemon Mansion: statue switch {state_label}")

    boulders = puzzle.get("boulders")
    if isinstance(boulders, Mapping):
        coords = boulders.get("boulders")
        if isinstance(coords, list) and coords:
            listed = ", ".join(
                f"({tile[0]},{tile[1]})"
                for tile in coords
                if isinstance(tile, (list, tuple)) and len(tile) >= 2
            )
            if listed:
                strength = boulders.get("strength_active")
                if strength is True:
                    strength_text = "; STRENGTH active"
                elif strength is False:
                    strength_text = "; STRENGTH inactive"
                else:
                    strength_text = ""
                parts.append(f"Strength boulders at {listed}{strength_text}")

    silph = puzzle.get("silph_co")
    if isinstance(silph, Mapping):
        floor = silph.get("floor")
        if isinstance(floor, str) and floor:
            has_key = silph.get("has_card_key")
            if has_key is True:
                card_text = "Card Key in bag"
            elif has_key is False:
                card_text = "no Card Key"
            else:
                card_text = "Card Key unknown"
            unlocked = silph.get("unlocked_doors")
            total = silph.get("total_doors")
            if isinstance(unlocked, int) and isinstance(total, int):
                parts.append(
                    f"Silph Co. {floor}: {card_text}, doors unlocked {unlocked}/{total}"
                )
            else:
                parts.append(f"Silph Co. {floor}: {card_text}")

    if not parts:
        return None
    return "PUZZLE STATE: " + " | ".join(parts)


__all__ = [
    "BIT_STRENGTH_ACTIVE",
    "CARD_KEY_ITEM_ID",
    "CINNABAR_MANSION_MAPS",
    "EVENT_1ST_LOCK_OPENED",
    "EVENT_2ND_LOCK_OPENED",
    "EVENT_IN_SAFARI_ZONE",
    "EVENT_MANSION_SWITCH_ON",
    "SAFARI_ZONE_MAPS",
    "SILPH_CO_FLOORS",
    "SPRITE_BOULDER",
    "VERMILION_GYM_MAP_ID",
    "extract_puzzle_state",
    "format_puzzle_state",
]
