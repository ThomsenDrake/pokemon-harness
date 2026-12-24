"""Gen 1 collision reader tests on synthetic WRAM/ROM bytes. No cartridge ROM."""
from __future__ import annotations

from pathlib import Path

from env.collision_gen1 import land_pair_edges, read_collision_gen1
from env.emulator import FakeEmulator
from env.frame_sink import FrameSinkConfig
from env.frame_sink_emulator import FrameSinkEmulator
from env.symbols import SymbolMap


def _symbols() -> SymbolMap:
    return SymbolMap(
        labels={
            "wCurMapWidth": 0xD100,
            "wCurMapHeight": 0xD101,
            "wOverworldMap": 0xC000,
            "wOverworldMapEnd": 0xC200,
            "wCurMapTileset": 0xD102,
            "wTilesetBlocksPtr": 0xD103,
            "wTilesetCollisionPtr": 0xD105,
            "wTilesetBank": 0xD107,
        }
    )


def test_read_collision_gen1_marks_walls_and_down_ledge_hops(tmp_path: Path) -> None:
    memory = {addr: 0 for addr in range(0xC000, 0xC200)}
    rom_bank1 = {addr: 0 for addr in range(0x4000, 0x4200)}

    # 2x3 blocks -> 4x6 walk tiles. Stride = width + 6.
    memory[0xD100] = 2
    memory[0xD101] = 3
    memory[0xD102] = 0  # OVERWORLD
    memory[0xD103] = 0x00  # wTilesetBlocksPtr = $4000
    memory[0xD104] = 0x40
    memory[0xD105] = 0x00  # wTilesetCollisionPtr = $4100
    memory[0xD106] = 0x41
    memory[0xD107] = 1

    rom_bank1[0x4100] = 0x00
    rom_bank1[0x4101] = 0x2C
    rom_bank1[0x4102] = 0xFF

    def fill_block(block_id: int, tile: int) -> None:
        base = 0x4000 + block_id * 16
        for i in range(16):
            rom_bank1[base + i] = tile

    fill_block(0, 0x00)  # passable land
    fill_block(1, 0x2C)  # standing tile above a south ledge
    fill_block(2, 0x37)  # ledge tiles
    # Bottom walk row of the ledge block is the landing: BL tiles at local y=3.
    for local_x in (0, 2):
        rom_bank1[0x4000 + 2 * 16 + 3 * 4 + local_x] = 0x00

    stride = 8
    origin = 0xC000 + 3 * stride + 3
    for x in range(2):
        memory[origin + x] = 1
        memory[origin + stride + x] = 2
        memory[origin + 2 * stride + x] = 0

    def read_byte(address: int) -> int:
        # The mapped switchable bank is a different bank from the tileset.
        if 0x4000 <= address < 0x8000:
            return 0xAA
        return int(memory.get(address, 0))

    def read_rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return int(memory.get(address, 0))
        assert bank == 1
        return int(rom_bank1.get(address, 0))

    collision = read_collision_gen1(_symbols(), read_byte, read_rom_byte)
    assert collision is not None
    assert collision["width"] == 4
    assert collision["height"] == 6
    impassable = {tuple(tile) for tile in collision["impassable"]}
    assert (0, 2) in impassable
    assert (0, 3) not in impassable
    hops = {(h["x"], h["y"], h["dir"], h["land_x"], h["land_y"]) for h in collision["hops"]}
    assert (0, 1, "DOWN", 0, 3) in hops
    assert not any(item[2] == "UP" for item in hops)

    # Without a banked reader, switchable-bank tileset pointers must not be decoded
    # from whichever ROM bank happens to be mapped.
    assert read_collision_gen1(_symbols(), read_byte, None) is None

    class BankedFake(FakeEmulator):
        def read_memory_byte(self, address: int) -> int:
            return read_byte(address)

        def read_rom_byte(self, bank: int, address: int) -> int:
            return read_rom_byte(bank, address)

    wrapped = FrameSinkEmulator(
        BankedFake(),
        FrameSinkConfig(path=tmp_path / "collision.rgb", fps=30.0, enabled=True),
    )
    try:
        wrapped_collision = read_collision_gen1(
            _symbols(), wrapped.read_memory_byte, wrapped.read_rom_byte
        )
    finally:
        wrapped.stop()
    assert wrapped_collision == collision
    assert collision["pair_edges"] == []


def _edge_set(edges: list[dict]) -> set[tuple[int, int, str]]:
    return {(edge["x"], edge["y"], edge["dir"]) for edge in edges}


def test_land_pair_edges_block_both_orders_and_directions() -> None:
    # Walk tiles hold the bottom-left 8x8 ids the engine compares.
    tile_ids = [
        [0x20, 0x05, 0x20],
        [0x05, 0x00, 0x00],
    ]
    pairs = [(0x11, 0x20, 0x05), (0x03, 0x30, 0x2E)]
    edges = _edge_set(land_pair_edges(tile_ids, set(), 0x11, pairs))
    # (0,0)=0x20 next to (1,0)=0x05, and the reverse order at (1,0)/(2,0).
    assert (0, 0, "RIGHT") in edges
    assert (1, 0, "LEFT") in edges
    assert (1, 0, "RIGHT") in edges
    assert (2, 0, "LEFT") in edges
    # Vertical neighbors: (0,0)=0x20 above (0,1)=0x05.
    assert (0, 0, "DOWN") in edges
    assert (0, 1, "UP") in edges
    # Unrelated tiles stay open.
    assert (1, 0, "DOWN") not in edges
    assert (1, 1, "RIGHT") not in edges


def test_land_pair_edges_ignore_other_tilesets() -> None:
    tile_ids = [[0x20, 0x05]]
    pairs = [(0x11, 0x20, 0x05), (0x03, 0x30, 0x2E)]
    assert land_pair_edges(tile_ids, set(), 0x03, pairs) == []
    assert land_pair_edges(tile_ids, set(), 0x00, pairs) == []
    forest = land_pair_edges([[0x30, 0x2E]], set(), 0x03, pairs)
    assert _edge_set(forest) == {(0, 0, "RIGHT"), (1, 0, "LEFT")}


def _pair_symbols() -> SymbolMap:
    labels = dict(_symbols().labels)
    labels["TilePairCollisionsLand"] = 0x0C7E
    return SymbolMap(labels=labels)


def test_read_collision_gen1_emits_pair_edges_from_rom_table() -> None:
    memory = {addr: 0 for addr in range(0xC000, 0xC200)}
    rom_bank0 = {addr: 0 for addr in range(0x0C7E, 0x0CA0)}
    rom_bank1 = {addr: 0 for addr in range(0x4000, 0x4200)}

    # 1x1 block -> 2x2 walk tiles. Stride = width + 6.
    memory[0xD100] = 1
    memory[0xD101] = 1
    memory[0xD102] = 0x11  # CAVERN
    memory[0xD103] = 0x00
    memory[0xD104] = 0x40
    memory[0xD105] = 0x00
    memory[0xD106] = 0x41
    memory[0xD107] = 1

    rom_bank1[0x4100] = 0x05
    rom_bank1[0x4101] = 0x20
    rom_bank1[0x4102] = 0xFF
    for i in range(16):
        rom_bank1[0x4000 + i] = 0x05
    # Bottom-left 8x8 of walk (0,0) and (1,0).
    rom_bank1[0x4000 + 1 * 4 + 0] = 0x20
    rom_bank1[0x4000 + 1 * 4 + 2] = 0x05

    stride = 7
    memory[0xC000 + 3 * stride + 3] = 0

    # Land table: cavern pair, forest pair, terminator. Contents come from ROM.
    table = (0x11, 0x20, 0x05, 0x03, 0x30, 0x2E, 0xFF)
    for offset, value in enumerate(table):
        rom_bank0[0x0C7E + offset] = value

    def read_byte(address: int) -> int:
        if 0x4000 <= address < 0x8000:
            return 0xAA
        if address in rom_bank0:
            return int(rom_bank0[address])
        return int(memory.get(address, 0))

    def read_rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return int(rom_bank0.get(address, 0))
        assert bank == 1
        return int(rom_bank1.get(address, 0))

    collision = read_collision_gen1(_pair_symbols(), read_byte, read_rom_byte)
    assert collision is not None
    assert collision["impassable"] == []
    assert _edge_set(collision["pair_edges"]) >= {
        (0, 0, "RIGHT"),
        (1, 0, "LEFT"),
    }

    # Same tiles on the forest tileset must not pick up the cavern pair.
    memory[0xD102] = 0x03
    forest = read_collision_gen1(_pair_symbols(), read_byte, read_rom_byte)
    assert forest is not None
    assert forest["pair_edges"] == []

    # Fallback address still works when the .sym omits the pret label.
    memory[0xD102] = 0x11
    unlabeled = read_collision_gen1(_symbols(), read_byte, read_rom_byte)
    assert unlabeled is not None
    assert _edge_set(unlabeled["pair_edges"]) >= {(0, 0, "RIGHT"), (1, 0, "LEFT")}
