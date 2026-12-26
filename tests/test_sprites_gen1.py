"""Gen 1 sprite-object reader tests on synthetic WRAM. No cartridge ROM."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from env.gamestate import read_game_status
from env.sprites_gen1 import (
    MAX_VISIBLE_OBJECTS,
    MOVEMENT_STAY,
    SPRITE_MAP_COORD_OFFSET,
    SPRITE_SLOT_SIZE,
    read_map_objects,
    sprite_label,
)
from env.symbols import SymbolMap
from tests.test_gym_agent import make_agent

# pret symbols/pokeblue.sym and pokered.sym
_LABELS = {
    "wSpriteStateData1": 0xC100,
    "wSpriteStateData2": 0xC200,
    "wYCoord": 0xD361,
    "wXCoord": 0xD362,
    "wCurMapHeight": 0xD368,
    "wCurMapWidth": 0xD369,
    "wNumSprites": 0xD4E1,
    "wToggleableObjectFlags": 0xD5A6,
    "wToggleableObjectList": 0xD5CE,
}

_WALK = 0xFE  # pret WALK / random movement


def _memory() -> dict[int, int]:
    memory = {addr: 0 for addr in range(0xC100, 0xC300)}
    memory[0xD361] = 7  # player y
    memory[0xD362] = 13  # player x
    memory[0xD368] = 8  # 16 walk tiles tall
    memory[0xD369] = 10  # 20 walk tiles wide
    memory[0xD4E1] = 0
    memory[0xD5CE] = 0xFF  # empty missable/toggleable list
    return memory


def _place(
    memory: dict[int, int],
    slot: int,
    *,
    x: int,
    y: int,
    picture_id: int = 1,
    movement: int = MOVEMENT_STAY,
) -> None:
    memory[0xC100 + slot * SPRITE_SLOT_SIZE] = picture_id
    memory[0xC200 + slot * SPRITE_SLOT_SIZE + 4] = y + SPRITE_MAP_COORD_OFFSET
    memory[0xC200 + slot * SPRITE_SLOT_SIZE + 5] = x + SPRITE_MAP_COORD_OFFSET
    memory[0xC200 + slot * SPRITE_SLOT_SIZE + 6] = movement
    memory[0xD4E1] = max(memory.get(0xD4E1, 0), slot)


def _read(memory: dict[int, int], labels: dict[str, int] | None = None) -> list[dict[str, Any]]:
    symbols = SymbolMap(labels=dict(labels or _LABELS))
    return read_map_objects(symbols, lambda address: memory.get(address, 0))


def _object(
    x: int,
    y: int,
    *,
    slot: int = 1,
    picture_id: int = 1,
    stationary: bool = True,
) -> dict[str, Any]:
    return {
        "x": x,
        "y": y,
        "stationary": stationary,
        "slot": slot,
        "sprite_id": picture_id,
        "sprite_name": sprite_label(picture_id),
    }


def test_empty_slots_are_skipped() -> None:
    memory = _memory()
    _place(memory, 1, x=12, y=6)
    # Slot 2 has leftover coords but picture ID 0.
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 4] = 6 + SPRITE_MAP_COORD_OFFSET
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 5] = 13 + SPRITE_MAP_COORD_OFFSET
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 6] = MOVEMENT_STAY
    memory[0xD4E1] = 2

    objects = _read(memory)
    assert objects == [_object(12, 6)]


def test_map_coordinates_subtract_sprite_offset() -> None:
    memory = _memory()
    # Raw MapY/MapX are offset by 4; observation coords must match wXCoord/wYCoord.
    memory[0xC100 + 1 * SPRITE_SLOT_SIZE] = 0x3D
    memory[0xC200 + 1 * SPRITE_SLOT_SIZE + 4] = 10  # -> y 6
    memory[0xC200 + 1 * SPRITE_SLOT_SIZE + 5] = 16  # -> x 12
    memory[0xC200 + 1 * SPRITE_SLOT_SIZE + 6] = MOVEMENT_STAY
    memory[0xD4E1] = 1

    objects = _read(memory)
    assert objects == [_object(12, 6, picture_id=0x3D)]


def test_stationary_and_moving_from_movement_byte() -> None:
    memory = _memory()
    _place(memory, 1, x=4, y=4, movement=MOVEMENT_STAY)
    _place(memory, 2, x=5, y=4, movement=_WALK)

    objects = {(obj["x"], obj["y"]): obj["stationary"] for obj in _read(memory)}
    assert objects[(4, 4)] is True
    assert objects[(5, 4)] is False


def test_hidden_missable_objects_are_skipped() -> None:
    memory = _memory()
    _place(memory, 1, x=12, y=6)
    _place(memory, 2, x=13, y=6)
    # pret IsObjectHidden: list pairs (sprite slot, global flag index); set bit = removed.
    memory[0xD5CE] = 2
    memory[0xD5CF] = 9
    memory[0xD5D0] = 0xFF
    memory[0xD5A6 + (9 >> 3)] = 1 << (9 & 7)

    objects = _read(memory)
    assert objects == [_object(12, 6)]


def test_legacy_missable_labels_hide_removed_objects() -> None:
    memory = _memory()
    _place(memory, 1, x=3, y=3)
    memory[0xD5CE] = 1
    memory[0xD5CF] = 0
    memory[0xD5D0] = 0xFF
    memory[0xD5A6] = 0b0000_0001
    labels = {
        key: value
        for key, value in _LABELS.items()
        if key not in {"wToggleableObjectFlags", "wToggleableObjectList"}
    }
    labels["wMissableObjectFlags"] = 0xD5A6
    labels["wMissableObjectList"] = 0xD5CE

    assert _read(memory, labels) == []


def test_off_map_objects_are_skipped() -> None:
    memory = _memory()
    _place(memory, 1, x=12, y=6)
    # Negative after the +4 bias.
    memory[0xC100 + 2 * SPRITE_SLOT_SIZE] = 1
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 4] = 2  # y = -2
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 5] = 8
    memory[0xC200 + 2 * SPRITE_SLOT_SIZE + 6] = MOVEMENT_STAY
    # Past the 20x16 walk grid.
    _place(memory, 3, x=20, y=6)
    memory[0xD4E1] = 3

    objects = _read(memory)
    assert objects == [_object(12, 6)]


def test_uncapped_read_returns_every_on_map_object() -> None:
    memory = _memory()
    memory[0xD368] = 16  # 32 walk tiles tall so y=7-10 stays on-map
    for slot in range(1, 11):
        _place(memory, slot, x=13, y=7 + slot)

    symbols = SymbolMap(labels=dict(_LABELS))
    objects = read_map_objects(
        symbols, lambda address: memory.get(address, 0), limit=None
    )
    assert len(objects) == 10


def test_cap_keeps_nearest_eight_on_map_objects() -> None:
    memory = _memory()
    memory[0xD368] = 16  # 32 walk tiles tall so y=7-10 stays on-map
    for slot in range(1, 11):
        _place(memory, slot, x=13, y=7 + slot)  # distances 1..10 south of player

    objects = _read(memory)
    assert len(objects) == MAX_VISIBLE_OBJECTS
    assert [(obj["x"], obj["y"]) for obj in objects] == [
        (13, 8),
        (13, 9),
        (13, 10),
        (13, 11),
        (13, 12),
        (13, 13),
        (13, 14),
        (13, 15),
    ]


def test_player_slot_is_not_listed() -> None:
    memory = _memory()
    memory[0xC100] = 1  # player picture ID
    memory[0xC204] = 7 + SPRITE_MAP_COORD_OFFSET
    memory[0xC205] = 13 + SPRITE_MAP_COORD_OFFSET
    memory[0xC206] = MOVEMENT_STAY
    _place(memory, 1, x=12, y=6)

    objects = _read(memory)
    assert objects == [_object(12, 6)]


def test_read_map_objects_includes_picture_id_and_label() -> None:
    memory = _memory()
    _place(memory, 1, x=4, y=4, picture_id=0x0C)  # SPRITE_SUPER_NERD
    _place(memory, 2, x=5, y=4, picture_id=0x29)  # SPRITE_NURSE
    _place(memory, 3, x=6, y=4, picture_id=0x3D)  # SPRITE_POKE_BALL
    _place(memory, 4, x=7, y=4, picture_id=0x3F)  # SPRITE_BOULDER
    memory[0xD4E1] = 4

    objects = {(obj["x"], obj["y"]): obj for obj in _read(memory)}
    assert objects[(4, 4)]["sprite_id"] == 0x0C
    assert objects[(4, 4)]["sprite_name"] == "super nerd"
    assert objects[(5, 4)]["sprite_name"] == "nurse"
    assert objects[(6, 4)]["sprite_name"] == "item ball"
    assert objects[(7, 4)]["sprite_name"] == "boulder"


def test_sprite_label_matches_pokered_constants() -> None:
    assert sprite_label(0x01) == "Red"
    assert sprite_label(0x02) == "Blue"
    assert sprite_label(0x03) == "Oak"
    assert sprite_label(0x0A) == "man"
    assert sprite_label(0x0C) == "super nerd"
    assert sprite_label(0x26) == "clerk"
    assert sprite_label(0x29) == "nurse"
    assert sprite_label(0x3D) == "item ball"
    assert sprite_label(0x3F) == "boulder"
    assert sprite_label(0x05) == "monster"


def test_unknown_sprite_ids_fall_back() -> None:
    assert sprite_label(0x1F) == "person"  # unused walking sprite
    assert sprite_label(0x00) == "person"
    assert sprite_label(0x44) == "object"  # unused still sprite
    assert sprite_label(0x99) == "object"
    memory = _memory()
    _place(memory, 1, x=12, y=6, picture_id=0x99)
    objects = _read(memory)
    assert objects[0]["sprite_id"] == 0x99
    assert objects[0]["sprite_name"] == "object"


def test_observation_lists_visible_objects_with_sprite_labels() -> None:
    memory = _memory()
    _place(memory, 1, x=12, y=6, picture_id=0x0C, movement=MOVEMENT_STAY)
    _place(memory, 2, x=13, y=6, picture_id=0x29, movement=MOVEMENT_STAY)
    objects = _read(memory)

    agent = make_agent()
    status = {
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": objects,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 13, "y": 7}}):
        text = agent._observation_text(status)

    assert "VISIBLE OBJECTS:" in text
    assert "- nurse at (13,6), stationary, adjacent UP" in text
    assert "- super nerd at (12,6), stationary" in text
    visible = text.lower().split("visible objects:", 1)[1].split("campaign:", 1)[0]
    assert "bill" not in visible


def test_observation_omits_section_when_no_objects() -> None:
    agent = make_agent()
    status = {"map_id": 0, "map_name": "Pallet Town", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status)
    assert "VISIBLE OBJECTS:" not in text


def test_observation_marks_moving_and_other_adjacency() -> None:
    agent = make_agent()
    status = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [
            {"x": 10, "y": 11, "stationary": False},
            {"x": 9, "y": 10, "stationary": True},
            {"x": 11, "y": 10, "stationary": True},
            {"x": 10, "y": 9, "stationary": True},
        ],
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 10, "y": 10}}):
        text = agent._observation_text(status)
    assert "- object at (10,9), stationary, adjacent UP" in text
    assert "- object at (10,11), moving, adjacent DOWN" in text
    assert "- object at (9,10), stationary, adjacent LEFT" in text
    assert "- object at (11,10), stationary, adjacent RIGHT" in text


def test_observation_uses_sprite_id_when_name_missing() -> None:
    agent = make_agent()
    status = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [{"x": 10, "y": 9, "stationary": True, "sprite_id": 0x3D}],
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 10, "y": 10}}):
        text = agent._observation_text(status)
    assert "- item ball at (10,9), stationary, adjacent UP" in text


def test_read_game_status_includes_map_objects() -> None:
    memory = _memory()
    memory[0xD35E] = 38
    memory[0xD732] = 0b0000_0001
    memory[0xCFCB] = 1
    _place(memory, 1, x=4, y=5)
    labels = {
        **_LABELS,
        "wCurMap": 0xD35E,
        "wStatusFlags6": 0xD732,
        "wUpdateSpritesEnabled": 0xCFCB,
        "wCurMapTileset": 0xD367,
    }
    status = read_game_status(SymbolMap(labels=labels), lambda address: memory.get(address, 0))
    assert status["game_started"] is True
    assert status["objects"] == [_object(4, 5)]
