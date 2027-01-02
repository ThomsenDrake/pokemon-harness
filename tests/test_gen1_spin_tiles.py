from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

from env.collision_gen1 import read_collision_gen1
from env.symbols import SymbolMap, parse_sym_file, read_pokemon_labels
from harness.actions.navigation import (
    BIT_SPINNING,
    MOVE_SETTLE_FRAMES,
    NavigationController,
    NavigationEnv,
    script_holds_movement,
)
from harness.actions.pathfinding import (
    astar,
    collision_constraints,
    cut_tree_first_blockers,
    walk_steps,
)
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.memory.world import WorldMemory
from harness.perception.events import format_last_input
from harness.runtime.autoplay import BIT_SCRIPTED_MOVEMENT_STATE


def _make_agent(config: HarnessConfig | None = None) -> GymAgent:
    cfg = config or HarnessConfig.eval_preset()
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=cfg)


def test_symbol_map_preserves_bank_rom_offset_and_simulated_joypad_index(
    tmp_path: Path,
) -> None:
    sym = tmp_path / "pokeblue.sym"
    sym.write_text(
        "\n".join(
            [
                "00:0c7e TilePairCollisionsLand",
                "00:cd38 wSimulatedJoypadStatesIndex",
                "00:d730 wStatusFlags5",
                "00:d736 wMovementFlags",
                "11:4e6d RocketHideout2ArrowTilePlayerMovement",
                "11:526b RocketHideout3ArrowTilePlayerMovement",
                "1d:4917 ViridianGymArrowTilePlayerMovement",
                "02024000 gSaveBlock1Ptr",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    symbols = parse_sym_file(sym)

    assert symbols.address("TilePairCollisionsLand") == 0x0C7E
    assert symbols.address("RocketHideout2ArrowTilePlayerMovement") == 0x4E6D
    assert symbols.address("gSaveBlock1Ptr") == 0x02024000

    assert symbols.bank_addr("TilePairCollisionsLand") == (0x00, 0x0C7E)
    assert symbols.bank_addr("RocketHideout2ArrowTilePlayerMovement") == (0x11, 0x4E6D)
    assert symbols.bank_addr("RocketHideout3ArrowTilePlayerMovement") == (0x11, 0x526B)
    assert symbols.bank_addr("ViridianGymArrowTilePlayerMovement") == (0x1D, 0x4917)
    assert symbols.bank_addr("wSimulatedJoypadStatesIndex") == (0x00, 0xCD38)
    assert symbols.bank_addr("gSaveBlock1Ptr") is None
    assert symbols.bank_addr("MissingSymbol") is None

    assert symbols.rom_offset("TilePairCollisionsLand") == 0x0C7E
    assert symbols.rom_offset("RocketHideout2ArrowTilePlayerMovement") == (
        0x11 * 0x4000 + (0x4E6D - 0x4000)
    )
    assert symbols.rom_offset("RocketHideout3ArrowTilePlayerMovement") == (
        0x11 * 0x4000 + (0x526B - 0x4000)
    )
    assert symbols.rom_offset("ViridianGymArrowTilePlayerMovement") == (
        0x1D * 0x4000 + (0x4917 - 0x4000)
    )
    assert symbols.rom_offset("wSimulatedJoypadStatesIndex") is None
    assert symbols.rom_offset("gSaveBlock1Ptr") is None

    memory = {0xCD38: 12, 0xD730: 0x80, 0xD736: 0x80}
    labels = read_pokemon_labels(symbols, lambda addr: memory.get(addr, 0))
    assert labels["simulated_joypad_index"] == 12
    assert labels["status_flags5"] == 0x80
    assert labels["movement_flags"] == 0x80

    backward = SymbolMap(labels={"wCurMap": 0xD35E})
    assert backward.address("wCurMap") == 0xD35E
    assert backward.bank_addr("wCurMap") is None
    assert backward.rom_offset("wCurMap") is None


def _build_synthetic_spinner_map(
    *,
    map_id: int,
    width_blocks: int,
    height_blocks: int,
    table_symbol: str,
    table_bank: int,
    table_addr: int,
    table_entries: list[tuple[int, int, int]],
    rle_blobs: dict[int, list[int]],
    impassable_blocks: set[tuple[int, int]] | None = None,
    pair_entries: list[tuple[int, int, int]] | None = None,
) -> tuple[SymbolMap, dict[int, int], dict[tuple[int, int], int]]:
    labels = {
        "wCurMap": 0xD35E,
        "wCurMapWidth": 0xD100,
        "wCurMapHeight": 0xD101,
        "wOverworldMap": 0xC000,
        "wOverworldMapEnd": 0xC800,
        "wCurMapTileset": 0xD102,
        "wTilesetBlocksPtr": 0xD103,
        "wTilesetCollisionPtr": 0xD105,
        "wTilesetBank": 0xD107,
        "TilePairCollisionsLand": 0x0C7E,
        table_symbol: table_addr,
    }
    banks = {
        "TilePairCollisionsLand": 0x00,
        table_symbol: table_bank,
    }
    symbols = SymbolMap(labels=labels, banks=banks)

    memory: dict[int, int] = {
        0xD35E: map_id,
        0xD100: width_blocks,
        0xD101: height_blocks,
        0xD102: 17,
        0xD103: 0x00,
        0xD104: 0x40,
        0xD105: 0x00,
        0xD106: 0x42,
        0xD107: 0x02,
    }
    stride = width_blocks + 6
    blocked_blocks = impassable_blocks or set()
    for by in range(height_blocks):
        for bx in range(width_blocks):
            idx = (by + 3) * stride + (bx + 3)
            memory[0xC000 + idx] = 1 if (bx, by) in blocked_blocks else 0

    rom: dict[tuple[int, int], int] = {}
    for i in range(16):
        rom[(0x02, 0x4000 + i)] = 0x00
        rom[(0x02, 0x4010 + i)] = 0x05
    rom[(0x02, 0x4200)] = 0x00
    rom[(0x02, 0x4201)] = 0xFF

    pair_offset = 0x0C7E
    for tset, tile_a, tile_b in pair_entries or []:
        rom[(0x00, pair_offset)] = tset
        rom[(0x00, pair_offset + 1)] = tile_a
        rom[(0x00, pair_offset + 2)] = tile_b
        pair_offset += 3
    rom[(0x00, pair_offset)] = 0xFF

    ptr = table_addr
    for sy, sx, rle_ptr in table_entries:
        rom[(table_bank, ptr)] = sy
        rom[(table_bank, ptr + 1)] = sx
        rom[(table_bank, ptr + 2)] = rle_ptr & 0xFF
        rom[(table_bank, ptr + 3)] = (rle_ptr >> 8) & 0xFF
        ptr += 4
    rom[(table_bank, ptr)] = 0xFF

    for rle_addr, data in rle_blobs.items():
        for idx, byte in enumerate(data):
            rom[(table_bank, rle_addr + idx)] = byte

    return symbols, memory, rom


def test_read_collision_gen1_decodes_rom_spinner_rle_tables_and_guards() -> None:
    symbols, memory, rom = _build_synthetic_spinner_map(
        map_id=200,
        width_blocks=12,
        height_blocks=12,
        table_symbol="RocketHideout2ArrowTilePlayerMovement",
        table_bank=0x11,
        table_addr=0x4E6D,
        table_entries=[
            (5, 17, 0x5000),
            (15, 17, 0x5020),
            (1, 1, 0x3FFF),
            (2, 2, 0x5040),
            (3, 3, 0x5060),
            (4, 4, 0x5080),
            (5, 5, 0x50A0),
        ],
        rle_blobs={
            0x5000: [0x20, 10, 0x40, 2, 0x20, 5, 0xFF],
            0x5020: [0x80, 1, 0xFF],
            0x5040: [0x99, 2, 0xFF],
            0x5060: [0x10, 40, 0xFF],
            0x5080: [0x10, 2, 0x20, 2, 0xFF],
            0x50A0: [0x10, 1] * 70,
        },
    )

    def read_byte(addr: int) -> int:
        return memory.get(addr, 0)

    def read_rom_byte(bank: int, addr: int) -> int:
        return rom.get((bank, addr), 0)

    collision = read_collision_gen1(symbols, read_byte, read_rom_byte)
    assert collision is not None
    hops = collision["hops"]
    assert all(h["kind"] == "spinner" for h in hops)

    hop_map = {(h["x"], h["y"], h["dir"]): (h["land_x"], h["land_y"]) for h in hops}
    assert hop_map[(17, 6, "UP")] == (2, 3)
    assert hop_map[(17, 4, "DOWN")] == (2, 3)
    assert hop_map[(16, 5, "RIGHT")] == (2, 3)
    assert hop_map[(18, 5, "LEFT")] == (2, 3)

    assert hop_map[(17, 16, "UP")] == (17, 16)
    assert hop_map[(16, 15, "RIGHT")] == (17, 16)

    for bad_trigger in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5)):
        bx, by = bad_trigger
        assert (bx, by + 1, "UP") not in hop_map


def test_read_collision_gen1_supports_all_three_maps_aliases_and_non_spinner_maps() -> None:
    cases = [
        (200, "RocketHideoutB2FArrowTilePlayerMovement", 0x11, 0x4E6D),
        (201, "RocketHideout3ArrowTilePlayerMovement", 0x11, 0x526B),
        (201, "RocketHideoutB3FArrowTilePlayerMovement", 0x11, 0x526B),
        (45, "ViridianGymArrowTilePlayerMovement", 0x1D, 0x4917),
    ]
    for map_id, sym_name, bank, addr in cases:
        symbols, memory, rom = _build_synthetic_spinner_map(
            map_id=map_id,
            width_blocks=6,
            height_blocks=6,
            table_symbol=sym_name,
            table_bank=bank,
            table_addr=addr,
            table_entries=[(3, 3, 0x5500)],
            rle_blobs={0x5500: [0x10, 4, 0xFF]},
        )
        collision = read_collision_gen1(
            symbols,
            lambda a, m=memory: m.get(a, 0),
            lambda b, a, r=rom: r.get((b, a), 0),
        )
        assert collision is not None
        hop_map = {
            (h["x"], h["y"], h["dir"]): (h["land_x"], h["land_y"])
            for h in collision["hops"]
            if h.get("kind") == "spinner"
        }
        assert hop_map[(3, 4, "UP")] == (7, 3)

    non_spinner_symbols, non_spinner_mem, non_spinner_rom = _build_synthetic_spinner_map(
        map_id=199,
        width_blocks=6,
        height_blocks=6,
        table_symbol="RocketHideout2ArrowTilePlayerMovement",
        table_bank=0x11,
        table_addr=0x4E6D,
        table_entries=[(3, 3, 0x5500)],
        rle_blobs={0x5500: [0x10, 4, 0xFF]},
    )
    non_spinner_collision = read_collision_gen1(
        non_spinner_symbols,
        lambda a: non_spinner_mem.get(a, 0),
        lambda b, a: non_spinner_rom.get((b, a), 0),
    )
    assert non_spinner_collision is not None
    assert non_spinner_collision["hops"] == []


def test_astar_admissibility_with_long_spinner_hop_and_backward_fling_avoidance() -> None:
    hops: dict[tuple[int, int, str], tuple[int, int]] = {
        (1, 0, "DOWN"): (17, 0),
        (2, 0, "RIGHT"): (4, 0),
        (4, 0, "RIGHT"): (6, 0),
        (6, 0, "RIGHT"): (8, 0),
        (8, 0, "RIGHT"): (10, 0),
        (10, 0, "RIGHT"): (12, 0),
        (12, 0, "RIGHT"): (14, 0),
        (14, 0, "RIGHT"): (16, 0),
    }
    path = astar((2, 0), (17, 0), set(), hops=hops, bounds=(20, 4))
    assert path == ["LEFT", "DOWN"]

    width, height = 24, 24
    impassable: list[list[int]] = []
    for x in range(width):
        if x not in (5, 17):
            impassable.append([x, 16])
    spinner_hops = [
        {"x": 17, "y": 15, "dir": "DOWN", "land_x": 17, "land_y": 15, "kind": "spinner"},
        {"x": 5, "y": 15, "dir": "DOWN", "land_x": 19, "land_y": 18, "kind": "spinner"},
    ]
    status: dict[str, Any] = {
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "exits": [{"x": 19, "y": 18, "to": "Rocket Hideout B4F"}],
        "connections": {},
        "objects": [],
        "collision": {
            "width": width,
            "height": height,
            "impassable": impassable,
            "hops": spinner_hops,
            "pair_edges": [],
        },
    }
    walls, hop_map, bounds = collision_constraints(status)
    route = astar((17, 15), (19, 18), walls, hops=hop_map, bounds=bounds)
    assert route is not None
    assert route[-1] == "DOWN"
    assert len(route) == 13
    cur = (17, 15)
    for d in route:
        next_steps = {sd: (nx, ny) for sd, nx, ny in walk_steps(cur[0], cur[1], walls, hop_map, (0, 23, 0, 23))}
        assert d in next_steps
        cur = next_steps[d]
    assert cur == (19, 18)

    status_trigger_npc = {**status, "objects": [{"x": 5, "y": 16, "slot": 1}]}
    walls_tn, hops_tn, bounds_tn = collision_constraints(status_trigger_npc)
    assert (5, 15, "DOWN") not in hops_tn
    assert "5,15,DOWN" in walls_tn
    assert astar((17, 15), (19, 18), walls_tn, hops=hops_tn, bounds=bounds_tn) is None

    status_land_npc = {**status, "objects": [{"x": 19, "y": 18, "slot": 2}]}
    walls_ln, hops_ln, bounds_ln = collision_constraints(status_land_npc)
    assert (5, 15, "DOWN") not in hops_ln
    assert "5,15,DOWN" in walls_ln
    assert astar((17, 15), (19, 18), walls_ln, hops=hops_ln, bounds=bounds_ln) is None


def test_cut_tree_first_blockers_never_treats_span1_spinner_hop_as_cut_tree() -> None:
    trees = {(2, 3)}
    hops = {(2, 2, "RIGHT"): (2, 3)}
    walls = {"2,2,DOWN", "1,3,RIGHT", "3,3,LEFT", "2,4,UP"}
    reached = cut_tree_first_blockers(
        (2, 2),
        walls,
        trees,
        hops=hops,
        bounds=(6, 6),
    )
    assert (2, 3) not in reached


def test_world_memory_records_spinner_only_exits_as_one_way_tokens() -> None:
    width, height = 24, 24
    impassable = [[x, 10] for x in range(width) if x != 5]
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "exits": [
            {"x": 20, "y": 15, "to": "Rocket Hideout B2F"},
            {"x": 19, "y": 5, "to": "Rocket Hideout B4F"},
        ],
        "connections": {},
        "objects": [],
        "collision": {
            "width": width,
            "height": height,
            "impassable": impassable,
            "hops": [
                {
                    "x": 5,
                    "y": 11,
                    "dir": "UP",
                    "land_x": 19,
                    "land_y": 5,
                    "kind": "spinner",
                }
            ],
            "pair_edges": [],
        },
    }
    world = WorldMemory()
    nav = NavigationController(
        world,
        NavigationEnv(
            state=lambda: {
                "pokemon": {"x": 10, "y": 15, "walk_counter": 0, "joy_ignore": 0},
                "status": status,
            },
            status=lambda: status,
            press=lambda _b: None,
            sequence=lambda _s: None,
            should_stop=lambda: False,
        ),
    )
    recorded = nav.observe_current_component(status, 10, 15, check_warp=False)
    assert recorded is True
    comps = world.map_components[201]
    assert len(comps) == 1
    assert (20, 15) in comps[0].warps
    assert (19, 5) not in comps[0].warps
    assert ("warp", 19, 5) in comps[0].one_way_tokens


class _SpinnerSlideSim:
    def __init__(
        self,
        *,
        start: tuple[int, int],
        facing: int = 0x00,
        spin_steps: list[tuple[int, int]],
        trigger_dir: str,
        trigger_from: tuple[int, int],
        frames_per_tile: int = 48,
        hops: list[dict[str, Any]] | None = None,
        impassable: list[list[int]] | None = None,
        width: int = 24,
        height: int = 24,
    ) -> None:
        self.x, self.y = start
        self.facing = facing
        self.spin_steps = list(spin_steps)
        self.trigger_dir = trigger_dir
        self.trigger_from = trigger_from
        self.frames_per_tile = frames_per_tile
        self.hops = list(hops or [])
        self.impassable = list(impassable or [])
        self.width = width
        self.height = height
        self.frame = 0
        self.total_waited_frames = 0
        self.presses: list[str] = []
        self._slide_index = 0
        self._slide_frame_budget = 0
        self._spinning = False

    def _active_pokemon(self) -> dict[str, Any]:
        remaining = len(self.spin_steps) - self._slide_index if self._spinning else 0
        substep_frames = max(1, self.frames_per_tile // 8)
        return {
            "x": self.x,
            "y": self.y,
            "facing": self.facing,
            "font_loaded": 0,
            "window_y": 0x90,
            "in_battle": 0,
            "walk_counter": (
                max(1, 8 - (self._slide_frame_budget // substep_frames))
                if self._spinning
                else 0
            ),
            "joy_ignore": 0xFF if self._spinning else 0,
            "status_flags5": BIT_SCRIPTED_MOVEMENT_STATE if self._spinning else 0,
            "status_flags7": 0,
            "movement_flags": BIT_SPINNING if self._spinning else 0,
            "simulated_joypad_index": remaining,
        }

    def status(self) -> dict[str, Any]:
        return {
            "game_started": True,
            "battle": None,
            "control": "OVERWORLD",
            "map_id": 201,
            "map_name": "Rocket Hideout B3F",
            "exits": [],
            "connections": {},
            "objects": [],
            "collision": {
                "width": self.width,
                "height": self.height,
                "impassable": self.impassable,
                "hops": self.hops,
                "pair_edges": [],
            },
        }

    def state(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "pokemon": self._active_pokemon(),
            "status": self.status(),
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.frame += 16
        if (self.x, self.y) == self.trigger_from and button == self.trigger_dir:
            self._spinning = True
            self._slide_index = 0
            self._slide_frame_budget = 0
            return
        delta = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}.get(
            button
        )
        if delta is not None:
            nx, ny = self.x + delta[0], self.y + delta[1]
            if 0 <= nx < self.width and 0 <= ny < self.height:
                self.x, self.y = nx, ny

    def sequence(self, commands: list[dict[str, Any]]) -> None:
        for cmd in commands:
            frames = int(cmd.get("frames") or 0)
            self.frame += frames
            self.total_waited_frames += frames
            if not self._spinning:
                continue
            self._slide_frame_budget += frames
            while (
                self._spinning
                and self._slide_frame_budget >= self.frames_per_tile
            ):
                self._slide_frame_budget -= self.frames_per_tile
                self.x, self.y = self.spin_steps[self._slide_index]
                self._slide_index += 1
                if self._slide_index >= len(self.spin_steps):
                    self._spinning = False
                    self._slide_frame_budget = 0


def test_script_holds_movement_includes_spinning_and_simulated_joypad_index() -> None:
    assert script_holds_movement({"movement_flags": BIT_SPINNING}) is True
    assert script_holds_movement({"simulated_joypad_index": 5}) is True
    assert (
        script_holds_movement(
            {
                "joy_ignore": 0,
                "status_flags5": 0,
                "status_flags7": 0,
                "movement_flags": 0,
                "simulated_joypad_index": 0,
            }
        )
        is False
    )


def test_wait_move_settle_and_goto_complete_17_tile_spinner_slide_without_timeout() -> None:
    spin_steps = [(10, 6 + i) for i in range(17)]
    assert spin_steps[-1] == (10, 22)
    sim = _SpinnerSlideSim(
        start=(10, 5),
        spin_steps=spin_steps,
        trigger_dir="DOWN",
        trigger_from=(10, 5),
        frames_per_tile=48,
        hops=[
            {
                "x": 10,
                "y": 5,
                "dir": "DOWN",
                "land_x": 10,
                "land_y": 22,
                "kind": "spinner",
            }
        ],
    )
    agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(agent, "state", side_effect=sim.state), patch.object(
        agent, "press", side_effect=sim.press
    ), patch.object(agent, "sequence", side_effect=sim.sequence):
        result = agent._tool_goto(12, 22)

    assert result["arrived"] is True
    assert (sim.x, sim.y) == (12, 22)
    assert sim.presses == ["DOWN", "RIGHT", "RIGHT"]
    assert sim.total_waited_frames >= 814
    assert sim._spinning is False


def test_wait_move_settle_breaks_on_frozen_spin_state() -> None:
    polls = 0
    waits: list[int] = []

    def frozen_state() -> dict[str, Any]:
        nonlocal polls
        polls += 1
        return {
            "pokemon": {
                "x": 10,
                "y": 10,
                "walk_counter": 4,
                "joy_ignore": 0xFF,
                "movement_flags": BIT_SPINNING,
                "status_flags5": BIT_SCRIPTED_MOVEMENT_STATE,
                "simulated_joypad_index": 5,
                "font_loaded": 0,
                "window_y": 0x90,
            },
            "status": {"map_id": 201, "battle": None},
        }

    nav = NavigationController(
        WorldMemory(),
        NavigationEnv(
            state=frozen_state,
            status=lambda: {"map_id": 201, "battle": None},
            press=lambda _b: None,
            sequence=lambda cmds: waits.extend(int(c["frames"]) for c in cmds),
            should_stop=lambda: False,
        ),
    )
    slid = nav.wait_move_settle(before_map=201)
    assert slid is True
    assert waits[0] == MOVE_SETTLE_FRAMES
    assert len(waits) < 10


def test_tool_move_and_last_input_report_backward_flinging_spinner_truthfully() -> None:
    sim = _SpinnerSlideSim(
        start=(17, 16),
        facing=0x04,
        spin_steps=[(17, 15), (17, 16)],
        trigger_dir="UP",
        trigger_from=(17, 16),
        frames_per_tile=48,
        hops=[
            {
                "x": 17,
                "y": 16,
                "dir": "UP",
                "land_x": 17,
                "land_y": 16,
                "kind": "spinner",
            }
        ],
    )
    agent = _make_agent(HarnessConfig.eval_preset())
    before_snap = {
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "x": 17,
        "y": 16,
        "facing": "UP",
        "dialogue": False,
        "menu": False,
        "battle": False,
        "screen_text": "",
    }
    with patch.object(agent, "state", side_effect=sim.state), patch.object(
        agent, "press", side_effect=sim.press
    ), patch.object(agent, "sequence", side_effect=sim.sequence):
        result = agent._tool_move("UP", 3)

    assert result["slid_on_spinner"] is True
    assert result["landed"] == [17, 16]
    assert result["walked"] == 1
    assert result["moved"] is True
    assert sim.presses == ["UP"]
    assert agent._walls.get(201, set()) == set()

    after_snap = dict(before_snap)
    last_input = format_last_input(
        "move",
        {"direction": "UP", "steps": 3},
        before_snap,
        after_snap,
        result,
    )
    assert "slid on spinner to (17,16)" in last_input
    assert "nothing changed" not in last_input
    assert "blocked" not in last_input


def test_tool_move_stops_remaining_steps_after_forward_spinner_slide() -> None:
    spin_steps = [(10, 6 + i) for i in range(12)]
    sim = _SpinnerSlideSim(
        start=(10, 5),
        facing=0x00,
        spin_steps=spin_steps,
        trigger_dir="DOWN",
        trigger_from=(10, 5),
        frames_per_tile=48,
        hops=[
            {
                "x": 10,
                "y": 5,
                "dir": "DOWN",
                "land_x": 10,
                "land_y": 17,
                "kind": "spinner",
            }
        ],
    )
    agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(agent, "state", side_effect=sim.state), patch.object(
        agent, "press", side_effect=sim.press
    ), patch.object(agent, "sequence", side_effect=sim.sequence):
        result = agent._tool_move("DOWN", 5)

    assert result["slid_on_spinner"] is True
    assert result["landed"] == [10, 17]
    assert result["walked"] == 1
    assert result["to"]["x"] == 10
    assert result["to"]["y"] == 17
    assert sim.presses == ["DOWN"]


def test_tool_move_detects_short_backward_spinner_hop_even_when_flags_clear_early() -> None:
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "control": "OVERWORLD",
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "exits": [],
        "connections": {},
        "objects": [],
        "collision": {
            "width": 24,
            "height": 24,
            "impassable": [],
            "hops": [
                {
                    "x": 17,
                    "y": 16,
                    "dir": "UP",
                    "land_x": 17,
                    "land_y": 16,
                    "kind": "spinner",
                }
            ],
            "pair_edges": [],
        },
    }
    presses: list[str] = []

    def state() -> dict[str, Any]:
        return {
            "pokemon": {
                "x": 17,
                "y": 16,
                "facing": 0x00,
                "font_loaded": 0,
                "window_y": 0x90,
                "walk_counter": 0,
                "joy_ignore": 0,
                "movement_flags": 0,
                "status_flags5": 0,
                "simulated_joypad_index": 0,
            },
            "status": status,
        }

    agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(agent, "state", side_effect=state), patch.object(
        agent, "press", side_effect=presses.append
    ), patch.object(agent, "sequence", side_effect=lambda _cmds: None):
        result = agent._tool_move("UP", 2)

    assert result["slid_on_spinner"] is True
    assert result["landed"] == [17, 16]
    assert result["walked"] == 1
    assert presses == ["UP"]
    assert agent._walls.get(201, set()) == set()


def test_self_loop_spinner_does_not_falsely_report_slide_when_input_swallowed() -> None:
    base_status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "control": "OVERWORLD",
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "exits": [],
        "connections": {},
        "objects": [],
        "collision": {
            "width": 24,
            "height": 24,
            "impassable": [],
            "hops": [
                {
                    "x": 17,
                    "y": 16,
                    "dir": "UP",
                    "land_x": 17,
                    "land_y": 16,
                    "kind": "spinner",
                }
            ],
            "pair_edges": [],
        },
    }
    cases = [
        (
            "dialogue",
            {"font_loaded": 1, "window_y": 0x60, "joy_ignore": 0, "status_flags5": 0},
            None,
        ),
        (
            "battle",
            {"font_loaded": 0, "window_y": 0x90, "joy_ignore": 0, "status_flags5": 0, "in_battle": 1},
            {"kind": "trainer"},
        ),
        (
            "script_lock",
            {"font_loaded": 0, "window_y": 0x90, "joy_ignore": 0xFF, "status_flags5": BIT_SCRIPTED_MOVEMENT_STATE},
            None,
        ),
    ]
    for _label, pk_overrides, battle_after_press in cases:
        pressed = False

        def make_state(
            overrides: dict[str, Any] = pk_overrides,
            battle_obj: dict[str, Any] | None = battle_after_press,
        ) -> dict[str, Any]:
            st = dict(base_status)
            pk: dict[str, Any] = {
                "x": 17,
                "y": 16,
                "facing": 0x04,
                "font_loaded": 0,
                "window_y": 0x90,
                "walk_counter": 0,
                "joy_ignore": 0,
                "movement_flags": 0,
                "status_flags5": 0,
                "status_flags7": 0,
                "simulated_joypad_index": 0,
                "in_battle": 0,
            }
            if pressed:
                pk.update(overrides)
                if battle_obj is not None:
                    st["battle"] = battle_obj
            return {"pokemon": pk, "status": st}

        def do_press(_btn: str) -> None:
            nonlocal pressed
            pressed = True

        agent = _make_agent(HarnessConfig.eval_preset())
        with patch.object(agent, "state", side_effect=make_state), patch.object(
            agent, "press", side_effect=do_press
        ), patch.object(agent, "sequence", side_effect=lambda _cmds: None):
            result = agent._tool_move("UP", 1)

        assert result["moved"] is False
        assert result["walked"] == 0
        assert not result.get("slid_on_spinner")
        assert agent._walls.get(201, set()) == set()


def test_exits_formatting_marks_exits_behind_backward_spinners_unreachable() -> None:
    width, height = 24, 24
    impassable = [[x, 12] for x in range(width) if x != 17]
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "control": "OVERWORLD",
        "map_id": 201,
        "map_name": "Rocket Hideout B3F",
        "exits": [
            {"x": 19, "y": 6, "to": "Rocket Hideout B4F"},
            {"x": 20, "y": 18, "to": "Rocket Hideout B2F"},
        ],
        "connections": {},
        "objects": [],
        "collision": {
            "width": width,
            "height": height,
            "impassable": impassable,
            "hops": [
                {
                    "x": 17,
                    "y": 13,
                    "dir": "UP",
                    "land_x": 17,
                    "land_y": 13,
                    "kind": "spinner",
                }
            ],
            "pair_edges": [],
        },
    }
    agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(
        agent,
        "state",
        return_value={
            "pokemon": {"x": 17, "y": 13, "walk_counter": 0, "joy_ignore": 0},
            "status": status,
        },
    ):
        lines = agent._nav.format_exits(status, 17, 13, status["exits"])

    line_by_coord = {line.split(" ", 1)[0]: line for line in lines}
    assert "not reachable from here" in line_by_coord["(19,6)"]
    assert "reachable" in line_by_coord["(20,18)"]
    assert "not reachable" not in line_by_coord["(20,18)"]


def test_invariants_eval_prompt_tools_comparability_hash_and_stream_preset_untouched() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="f4d55602",
        git_dirty=False,
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT_BASE.encode("utf-8")).hexdigest()
        == "5ba754d892b8c7b735cb0c50dd9d26c92b3d24ac4170778b493f10300491fd50"
    )
    assert len(EVAL_TOOLS) == 15
    assert (
        manifest["system_prompt_sha256"]
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        manifest["tool_schemas_sha256"]
        == "cd5e74265a62d2056c73af99469b5646c14677f849ea6982b375b661116b2b0a"
    )
    assert (
        manifest["comparability_hash"]
        == "ab2e9d6186052397aa39cc8753186e284fc034bfbf0c470843cf9d4290e4d888"
    )

    stream = HarnessConfig.stream_preset()
    assert stream.guidance_mode == "walkthrough"
    assert stream.semantic_actions is False
    assert stream.puzzle_state is False
    assert stream.free_memory_turn is False
    assert stream.factual_journal is False
    assert stream.rom_oracle_nav is True
    assert stream.strategy_prompt is True
