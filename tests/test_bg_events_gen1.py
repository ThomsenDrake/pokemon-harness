"""Gen 1 background interactable reader and observation tests."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from env.bg_events_gen1 import read_bg_interactables
from env.collision_gen1 import MAP_BORDER, read_collision_gen1
from env.paths import PROJECT_ROOT
from env.sprites_gen1 import adjacent_direction
from env.symbols import SymbolMap, parse_sym_file
from tests.test_goto_collision import GridGame, _run_goto
from tests.test_goto_interact import _facing_name
from tests.test_gym_agent import make_agent

ROM_PATH = PROJECT_ROOT / "roms" / "pokered.gbc"
SYM_PATH = PROJECT_ROOT / "roms" / "pokered.sym"

BILLS_HOUSE = 88
VIRIDIAN_POKECENTER = 41
PALLET_TOWN = 0
ROUTE_1 = 12
ROUTE_21 = 32
VIRIDIAN_CITY = 1
CELADON_HOTEL = 140
CERULEAN_TRASHED_HOUSE = 62

# pret WRAM / ROM labels used by the synthetic reader tests.
_LABELS = {
    "wCurMap": 0xD35E,
    "wYCoord": 0xD361,
    "wXCoord": 0xD362,
    "wCurMapHeight": 0xD368,
    "wCurMapWidth": 0xD369,
    "wNumSigns": 0xD4B0,
    "wSignCoords": 0xD4B1,
    "wNumberOfWarps": 0xD3AE,
    "wWarpEntries": 0xD3AF,
}


def _rom_reader(rom: bytes):
    def read_rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return rom[address]
        return rom[bank * 0x4000 + (address - 0x4000)]

    return read_rom_byte


def _load_map_memory(
    symbols: SymbolMap, rom: bytes, map_id: int, x: int, y: int
) -> dict[int, int]:
    """Fill the WRAM fields the live collision/bg readers use for one map."""
    read_rom = _rom_reader(rom)
    header_ptrs = symbols.address("MapHeaderPointers") or 0x01AE
    header_banks = symbols.address("MapHeaderBanks") or 0x423D
    banks_bank = 0 if header_banks < 0x4000 else 3
    tilesets = symbols.address("Tilesets") or 0x47BE
    tilesets_bank = 0 if tilesets < 0x4000 else 3
    map_bank = read_rom(banks_bank, header_banks + map_id)
    header = read_rom(0, header_ptrs + map_id * 2) | (
        read_rom(0, header_ptrs + map_id * 2 + 1) << 8
    )
    tileset = read_rom(map_bank, header)
    height_blocks = read_rom(map_bank, header + 1)
    width_blocks = read_rom(map_bank, header + 2)
    blocks_ptr = read_rom(map_bank, header + 3) | (read_rom(map_bank, header + 4) << 8)
    tileset_entry = tilesets + tileset * 12
    tileset_bank = read_rom(tilesets_bank, tileset_entry)
    tileset_blocks = read_rom(tilesets_bank, tileset_entry + 1) | (
        read_rom(tilesets_bank, tileset_entry + 2) << 8
    )
    tileset_coll = read_rom(tilesets_bank, tileset_entry + 5) | (
        read_rom(tilesets_bank, tileset_entry + 6) << 8
    )

    memory: dict[int, int] = {}
    memory[symbols.address("wCurMap")] = map_id
    memory[symbols.address("wCurMapTileset")] = tileset
    memory[symbols.address("wCurMapHeight")] = height_blocks
    memory[symbols.address("wCurMapWidth")] = width_blocks
    memory[symbols.address("wXCoord")] = x
    memory[symbols.address("wYCoord")] = y
    blocks_ptr_addr = symbols.address("wTilesetBlocksPtr")
    coll_ptr_addr = symbols.address("wTilesetCollisionPtr")
    memory[blocks_ptr_addr] = tileset_blocks & 0xFF
    memory[blocks_ptr_addr + 1] = tileset_blocks >> 8
    if coll_ptr_addr is not None:
        memory[coll_ptr_addr] = tileset_coll & 0xFF
        memory[coll_ptr_addr + 1] = tileset_coll >> 8
    memory[symbols.address("wTilesetBank")] = tileset_bank

    map_addr = symbols.address("wOverworldMap")
    stride = width_blocks + MAP_BORDER * 2
    connections = read_rom(map_bank, header + 9)
    cursor = header + 10
    for bit in (0x08, 0x04, 0x02, 0x01):
        if connections & bit:
            cursor += 11
    object_ptr = read_rom(map_bank, cursor) | (read_rom(map_bank, cursor + 1) << 8)
    object_bank = 0 if object_ptr < 0x4000 else map_bank
    border = read_rom(object_bank, object_ptr)
    for by in range(height_blocks + MAP_BORDER * 2):
        for bx in range(stride):
            memory[map_addr + by * stride + bx] = border
    blocks_bank = 0 if blocks_ptr < 0x4000 else map_bank
    for by in range(height_blocks):
        for bx in range(width_blocks):
            block_id = read_rom(blocks_bank, blocks_ptr + by * width_blocks + bx)
            dest = map_addr + (by + MAP_BORDER) * stride + (bx + MAP_BORDER)
            memory[dest] = block_id

    warp_count = read_rom(object_bank, object_ptr + 1)
    warp_cursor = object_ptr + 2
    num_warps = symbols.address("wNumberOfWarps")
    warp_entries = symbols.address("wWarpEntries")
    if num_warps is not None:
        memory[num_warps] = warp_count
    if warp_entries is not None:
        for index in range(warp_count):
            memory[warp_entries + index * 4] = read_rom(object_bank, warp_cursor)
            memory[warp_entries + index * 4 + 1] = read_rom(object_bank, warp_cursor + 1)
            warp_cursor += 4
    sign_cursor = object_ptr + 2 + warp_count * 4
    sign_count = read_rom(object_bank, sign_cursor)
    sign_cursor += 1
    num_signs = symbols.address("wNumSigns")
    sign_coords = symbols.address("wSignCoords")
    if num_signs is not None:
        memory[num_signs] = sign_count
    if sign_coords is not None:
        for index in range(sign_count):
            memory[sign_coords + index * 2] = read_rom(object_bank, sign_cursor)
            memory[sign_coords + index * 2 + 1] = read_rom(object_bank, sign_cursor + 1)
            sign_cursor += 3
    return memory


def _read_map(
    map_id: int, x: int, y: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    symbols = parse_sym_file(SYM_PATH)
    rom = ROM_PATH.read_bytes()
    memory = _load_map_memory(symbols, rom, map_id, x, y)
    read_byte = lambda address: memory.get(address, 0)
    items = read_bg_interactables(
        symbols,
        read_byte,
        _rom_reader(rom),
        player_x=x,
        player_y=y,
        limit=None,
    )
    collision = read_collision_gen1(symbols, read_byte, _rom_reader(rom))
    return items, collision


def _visible_block(text: str) -> str:
    if "VISIBLE OBJECTS:" not in text:
        return ""
    return text.split("VISIBLE OBJECTS:", 1)[1].split("GOAL:", 1)[0]


def _synthetic_memory(*, map_id: int, x: int, y: int, signs: list[tuple[int, int]]) -> dict[int, int]:
    memory = {
        0xD35E: map_id,
        0xD362: x,
        0xD361: y,
        0xD368: 9,
        0xD369: 10,
        0xD4B0: len(signs),
    }
    for index, (sx, sy) in enumerate(signs):
        memory[0xD4B1 + index * 2] = sy
        memory[0xD4B2 + index * 2] = sx
    return memory


def _synthetic_rom(*, map_id: int, events: list[tuple[int, int, int, int]]) -> dict[tuple[int, int], int]:
    """Hidden-event table: (x, y, func_bank, func_addr)."""
    rom: dict[tuple[int, int], int] = {
        (0x11, 0x6A40): map_id,
        (0x11, 0x6A41): 0xFF,
        (0x11, 0x6A96): 0x00,
        (0x11, 0x6A97): 0x6B,
    }
    cursor = 0x6B00
    for x, y, func_bank, func_addr in events:
        rom[(0x11, cursor)] = y
        rom[(0x11, cursor + 1)] = x
        rom[(0x11, cursor + 2)] = 0
        rom[(0x11, cursor + 3)] = func_bank
        rom[(0x11, cursor + 4)] = func_addr & 0xFF
        rom[(0x11, cursor + 5)] = func_addr >> 8
        cursor += 6
    rom[(0x11, cursor)] = 0xFF
    return rom


def _read_synthetic(
    memory: dict[int, int], rom: dict[tuple[int, int], int]
) -> list[dict[str, Any]]:
    def read_rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return rom.get((0, address), 0)
        return rom.get((bank, address), 0)

    return read_bg_interactables(
        SymbolMap(labels=_LABELS),
        lambda address: memory.get(address, 0),
        read_rom_byte,
        player_x=memory[0xD362],
        player_y=memory[0xD361],
        limit=None,
    )


def test_synthetic_pc_hidden_event_is_listed() -> None:
    memory = _synthetic_memory(map_id=BILLS_HOUSE, x=1, y=5, signs=[])
    rom = _synthetic_rom(map_id=BILLS_HOUSE, events=[(1, 4, 0x07, 0x6B6E)])
    items = _read_synthetic(memory, rom)
    assert items == [{"x": 1, "y": 4, "kind": "PC/computer"}]
    agent = make_agent()
    status = {
        "map_id": BILLS_HOUSE,
        "map_name": "Bills House",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 1, "y": 5}}):
        text = agent._observation_text(status)
    assert "- PC/computer at (1,4), adjacent UP" in text


def test_synthetic_bg_event_on_a_warp_is_an_exit() -> None:
    memory = _synthetic_memory(map_id=CERULEAN_TRASHED_HOUSE, x=3, y=1, signs=[(3, 0)])
    memory[0xD3AE] = 1
    memory[0xD3AF] = 0
    memory[0xD3B0] = 3
    rom = {(0x11, 0x6A40): 0xFF}
    items = _read_synthetic(memory, rom)
    assert items == [{"x": 3, "y": 0, "kind": "exit"}]
    agent = make_agent()
    status = {
        "map_id": CERULEAN_TRASHED_HOUSE,
        "map_name": "Cerulean Trashed House",
        "party": [],
        "badges": [],
        "money": 0,
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 3, "y": 1}}):
        text = agent._observation_text(status)
    assert "- exit at (3,0), adjacent UP" in text
    assert "sign at (3,0)" not in text


def test_synthetic_sign_is_listed() -> None:
    memory = _synthetic_memory(map_id=PALLET_TOWN, x=7, y=10, signs=[(7, 9)])
    rom = {(0x11, 0x6A40): 0xFF}
    items = _read_synthetic(memory, rom)
    assert items == [{"x": 7, "y": 9, "kind": "sign"}]
    agent = make_agent()
    status = {
        "map_id": PALLET_TOWN,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 0,
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 7, "y": 10}}):
        text = agent._observation_text(status)
    assert "- sign at (7,9), adjacent UP" in text


def test_synthetic_map_with_none_adds_nothing() -> None:
    memory = _synthetic_memory(map_id=ROUTE_21, x=5, y=5, signs=[])
    rom = {(0x11, 0x6A40): 0xFF}
    items = _read_synthetic(memory, rom)
    assert items == []
    agent = make_agent()
    status = {
        "map_id": ROUTE_21,
        "map_name": "Route 21",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 5, "y": 5}}):
        text = agent._observation_text(status)
    assert "VISIBLE OBJECTS:" not in text


def test_hidden_items_are_omitted_from_synthetic_table() -> None:
    memory = _synthetic_memory(map_id=VIRIDIAN_CITY, x=14, y=5, signs=[])
    rom = _synthetic_rom(map_id=VIRIDIAN_CITY, events=[(14, 4, 0x1D, 0x6688)])
    assert _read_synthetic(memory, rom) == []


def test_observation_lists_bg_interactables_without_story_text() -> None:
    agent = make_agent()
    status = {
        "map_id": BILLS_HOUSE,
        "map_name": "Bills House",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": [{"x": 1, "y": 4, "kind": "PC/computer"}],
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 2, "y": 4}}):
        text = agent._observation_text(status)
    assert "VISIBLE OBJECTS:" in text
    assert "- PC/computer at (1,4), adjacent LEFT" in text
    lowered = _visible_block(text).lower()
    for banned in ("bill", "cell separator", "ticket", "press a"):
        assert banned not in lowered


def test_observation_keeps_sprites_and_bg_interactables() -> None:
    agent = make_agent()
    status = {
        "map_id": VIRIDIAN_POKECENTER,
        "map_name": "Viridian Pokecenter",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [{"x": 3, "y": 5, "stationary": True, "sprite_name": "nurse"}],
        "bg_objects": [{"x": 13, "y": 3, "kind": "PC/computer"}],
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 13, "y": 4}}):
        text = agent._observation_text(status)
    assert "- nurse at (3,5), stationary" in text
    assert "- PC/computer at (13,3), adjacent UP" in text


def test_goto_listed_pc_tile_arrives_adjacent_and_faces() -> None:
    game = GridGame(8, 8, start=(1, 6), blocked={(1, 4), (2, 4)})
    game.facing = 0x00
    result = _run_goto(make_agent(), game, 1, 4)
    assert result.get("no_path") is not True
    assert result.get("arrived") is False
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert abs(game.x - 1) + abs(game.y - 4) == 1
    assert (game.x, game.y) != (1, 4)
    assert adjacent_direction(game.x, game.y, 1, 4) == _facing_name(game)


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_bills_house_lists_pc_coords() -> None:
    items, collision = _read_map(BILLS_HOUSE, 1, 5)
    assert {"x": 1, "y": 4, "kind": "PC/computer"} in items
    assert collision is not None
    assert [1, 4] in collision["impassable"]
    agent = make_agent()
    status = {
        "map_id": BILLS_HOUSE,
        "map_name": "Bills House",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 1, "y": 5}}):
        text = agent._observation_text(status)
    assert "VISIBLE OBJECTS:" in text
    assert "- PC/computer at (1,4), adjacent UP" in text


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_pokecenter_lists_pc_coords() -> None:
    items, _collision = _read_map(VIRIDIAN_POKECENTER, 13, 4)
    assert {"x": 13, "y": 3, "kind": "PC/computer"} in items
    hotel, _ = _read_map(CELADON_HOTEL, 13, 4)
    assert (13, 3) not in {(item["x"], item["y"]) for item in hotel}
    agent = make_agent()
    status = {
        "map_id": VIRIDIAN_POKECENTER,
        "map_name": "Viridian Pokecenter",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 13, "y": 4}}):
        text = agent._observation_text(status)
    assert "- PC/computer at (13,3), adjacent UP" in text


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_trashed_house_warp_bg_event_is_an_exit() -> None:
    items, _ = _read_map(CERULEAN_TRASHED_HOUSE, 3, 1)
    tiles = {(item["x"], item["y"]): item["kind"] for item in items}
    assert tiles.get((3, 0)) == "exit"
    assert "sign" not in tiles.values()
    assert {"x": 1, "y": 1, "kind": "bookshelf"} in items
    agent = make_agent()
    status = {
        "map_id": CERULEAN_TRASHED_HOUSE,
        "map_name": "Cerulean Trashed House",
        "party": [],
        "badges": [],
        "money": 0,
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 3, "y": 1}}):
        text = agent._observation_text(status)
    visible = _visible_block(text)
    assert "- exit at (3,0), adjacent UP" in visible
    assert "sign at (3,0)" not in visible


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_outdoor_sign_is_listed() -> None:
    pallet, _ = _read_map(PALLET_TOWN, 7, 10)
    assert {"x": 7, "y": 9, "kind": "sign"} in pallet
    route1, _ = _read_map(ROUTE_1, 9, 28)
    assert {"x": 9, "y": 27, "kind": "sign"} in route1
    agent = make_agent()
    status = {
        "map_id": PALLET_TOWN,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 0,
        "bg_objects": pallet,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 7, "y": 10}}):
        text = agent._observation_text(status)
    assert "- sign at (7,9), adjacent UP" in text


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_map_with_no_bg_interactables_adds_nothing() -> None:
    items, _ = _read_map(ROUTE_21, 10, 20)
    assert items == []
    agent = make_agent()
    status = {
        "map_id": ROUTE_21,
        "map_name": "Route 21",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [],
        "bg_objects": items,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 10, "y": 20}}):
        text = agent._observation_text(status)
    assert "VISIBLE OBJECTS:" not in text


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_hidden_items_are_not_listed() -> None:
    items, _ = _read_map(VIRIDIAN_CITY, 14, 5)
    assert (14, 4) not in {(item["x"], item["y"]) for item in items}


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_goto_pokecenter_pc_from_the_west_routes_south() -> None:
    items, collision = _read_map(VIRIDIAN_POKECENTER, 12, 3)
    assert {"x": 13, "y": 3, "kind": "PC/computer"} in items
    assert collision is not None
    blocked = {tuple(tile) for tile in collision["impassable"]}
    game = GridGame(
        collision["width"], collision["height"], start=(12, 3), blocked=blocked
    )
    game.facing = 0x0C
    original_state = game.state

    def state() -> dict[str, Any]:
        payload = original_state()
        payload["status"]["bg_objects"] = items
        return payload

    game.state = state  # type: ignore[method-assign]
    result = _run_goto(make_agent(), game, 13, 3)
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert (game.x, game.y) == (13, 4)
    assert _facing_name(game) == "UP"


@pytest.mark.skipif(
    not ROM_PATH.exists() or not SYM_PATH.exists(),
    reason="roms/pokered.gbc is generated locally",
)
def test_goto_bills_house_pc_on_rom_collision() -> None:
    items, collision = _read_map(BILLS_HOUSE, 1, 6)
    assert {"x": 1, "y": 4, "kind": "PC/computer"} in items
    assert collision is not None
    blocked = {tuple(tile) for tile in collision["impassable"]}
    game = GridGame(
        collision["width"], collision["height"], start=(1, 6), blocked=blocked
    )
    game.facing = 0x00
    original_state = game.state

    def state() -> dict[str, Any]:
        payload = original_state()
        payload["status"]["bg_objects"] = items
        return payload

    game.state = state  # type: ignore[method-assign]
    result = _run_goto(make_agent(), game, 1, 4)
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert abs(game.x - 1) + abs(game.y - 4) == 1
    assert adjacent_direction(game.x, game.y, 1, 4) == _facing_name(game)
