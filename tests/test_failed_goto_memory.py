"""Failed goto memory: record no_path, scope by pocket, persist, render."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import MAX_FAILED_GOTO_LINES, MAX_FAILED_GOTOS
from tests.test_exit_reachability import _observe, _split_map
from tests.test_goto_collision import GridGame, _MAP_ID, _ledge_map, _run_goto
from tests.test_gym_agent import make_agent


FAR_EXIT = {"x": 5, "y": 1, "to": "Mt Moon B1F"}
NEAR_EXIT = {"x": 1, "y": 1, "to": "Mt Moon 1F"}


def _exits_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))


def test_no_path_records_count_and_renders_on_exits() -> None:
    agent = make_agent()
    agent._turn_counter = 17
    game = _split_map(start=(1, 2))
    first = _run_goto(agent, game, 5, 1)
    assert first.get("no_path") is True
    second = _run_goto(agent, game, 5, 1)
    assert second.get("no_path") is True

    assert len(agent._failed_gotos) == 1
    entry = agent._failed_gotos[0]
    assert entry["map_id"] == _MAP_ID
    assert entry["tx"] == 5 and entry["ty"] == 1
    assert entry["count"] == 2
    assert entry["last_turn"] == 17
    assert (entry["seed_x"], entry["seed_y"]) == (1, 2)

    text = _observe(agent, game, [FAR_EXIT, NEAR_EXIT])
    exits = _exits_line(text)
    assert (
        "(5,1) -> Mt Moon B1F not reachable from here; goto failed 2x from this area not taken yet"
        in exits
    )
    assert "(1,1) -> Mt Moon 1F reachable not taken yet" in exits
    assert "FAILED GOTOS:" not in text
    lowered = exits.lower()
    assert "try" not in lowered
    assert "do not" not in lowered


def test_failed_goto_is_scoped_to_the_pocket_that_failed() -> None:
    agent = make_agent()
    left = _split_map(start=(1, 2))
    # Seal (6,4) so neither pocket can walk there.
    left.blocked |= {(5, 4), (6, 3), (6, 4)}
    result = _run_goto(agent, left, 6, 4)
    assert result.get("no_path") is True
    left_text = _observe(agent, left, [FAR_EXIT, NEAR_EXIT])
    assert "FAILED GOTOS: (6,4) failed 1x" in left_text

    right = _split_map(start=(5, 2))
    right.blocked |= {(5, 4), (6, 3), (6, 4)}
    right_text = _observe(agent, right, [FAR_EXIT, NEAR_EXIT])
    # Same map and still unreachable, but this pocket never failed that goto.
    assert "FAILED GOTOS:" not in right_text
    assert "goto failed" not in right_text
    # The far exit is reachable from the right pocket, so it is not tagged failed.
    assert "(5,1) -> Mt Moon B1F reachable" in _exits_line(right_text)


def test_success_clears_failed_goto_for_that_target() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(5) for y in range(5) if y != 2 or x in (0, 4)}
    game = GridGame(5, 5, start=(1, 2), blocked=blocked)
    agent._walls[_MAP_ID] = {"2,2,RIGHT"}
    failed = _run_goto(agent, game, 3, 2)
    assert failed.get("no_path") is True
    assert agent._failed_gotos

    agent._walls[_MAP_ID] = set()
    arrived = _run_goto(agent, game, 3, 2)
    assert arrived["arrived"] is True
    assert agent._failed_gotos == []

    game.x, game.y = 1, 2
    text = _observe(agent, game, [{"x": 3, "y": 2, "to": "outside"}])
    assert "goto failed" not in text


def test_reachable_target_is_ignored_even_if_a_stale_entry_remains() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(1, 2))
    agent._failed_gotos = [
        {
            "map_id": _MAP_ID,
            "seed_x": 1,
            "seed_y": 2,
            "tx": 3,
            "ty": 2,
            "count": 4,
            "last_turn": 9,
        }
    ]
    text = _observe(agent, game, [{"x": 3, "y": 2, "to": "outside"}])
    assert "goto failed" not in text
    assert agent._failed_gotos == []


def test_failed_gotos_line_is_capped_and_omits_listed_exits() -> None:
    agent = make_agent()
    game = GridGame(9, 9, start=(1, 1))
    exits = [{"x": 7, "y": 7, "to": "outside"}]
    agent._failed_gotos = [
        {
            "map_id": _MAP_ID,
            "seed_x": 1,
            "seed_y": 1,
            "tx": 7,
            "ty": 7,
            "count": 9,
            "last_turn": 3,
        }
    ]
    for i in range(MAX_FAILED_GOTO_LINES + 2):
        agent._failed_gotos.append(
            {
                "map_id": _MAP_ID,
                "seed_x": 1,
                "seed_y": 1,
                "tx": i,
                "ty": 8,
                "count": i + 1,
                "last_turn": 10 + i,
            }
        )
    # Seal the south rows so those solid targets have no reachable neighbour
    # and the entries are not cleared by the adjacent-approach planner.
    game.blocked |= {(x, y) for x in range(9) for y in (6, 7, 8)}

    text = _observe(agent, game, exits)
    line = next(row for row in text.splitlines() if row.startswith("FAILED GOTOS:"))
    listed = line.removeprefix("FAILED GOTOS: ").split(", ")
    assert len(listed) == MAX_FAILED_GOTO_LINES
    assert "(7,7)" not in line
    # Highest counts first: tx 7..2 on y=8, counts 8..3.
    assert listed[0].startswith("(7,8) failed 8x")
    assert "(0,8)" not in line
    assert "(1,8)" not in line
    assert "goto failed 9x from this area" in _exits_line(text)


def test_ledge_does_not_merge_or_erase_the_lower_pocket_failure() -> None:
    agent = make_agent()
    below = _ledge_map(start=(2, 3))
    failed = _run_goto(agent, below, 2, 1)
    assert failed.get("no_path") is True
    assert len(agent._failed_gotos) == 1

    above = _ledge_map(start=(2, 1))
    above_text = _observe(agent, above, [{"x": 2, "y": 1, "to": "upper pocket"}])
    # The upper tile is reachable from here, but that must not delete the
    # lower pocket's failure: the ledge only walks one way.
    assert len(agent._failed_gotos) == 1
    assert "goto failed" not in above_text

    below_text = _observe(agent, below, [{"x": 2, "y": 1, "to": "upper pocket"}])
    assert "goto failed 1x from this area" in below_text
    assert len(agent._failed_gotos) == 1


def test_resume_keeps_a_new_failure_when_the_store_is_full() -> None:
    agent = make_agent()
    game = _split_map(start=(1, 2))
    status = game.state()["status"]
    for i in range(MAX_FAILED_GOTOS):
        agent._turn_counter = 40 + i
        agent._record_failed_goto(_MAP_ID, 1, 2, 20 + i, 1, status)
    assert len(agent._failed_gotos) == MAX_FAILED_GOTOS
    oldest = agent._failed_gotos[0]["tx"]

    agent._turn_counter = 1
    agent._record_failed_goto(_MAP_ID, 1, 2, 99, 1, status)
    assert len(agent._failed_gotos) == MAX_FAILED_GOTOS
    assert agent._failed_gotos[-1]["tx"] == 99
    assert agent._failed_gotos[-1]["last_turn"] == 1
    assert all(entry["tx"] != oldest for entry in agent._failed_gotos)


def test_failed_goto_store_is_capped() -> None:
    agent = make_agent()
    game = _split_map(start=(1, 2))
    status = game.state()["status"]
    for i in range(MAX_FAILED_GOTOS + 3):
        agent._turn_counter = i + 1
        agent._record_failed_goto(_MAP_ID, 1, 2, 20 + i, 1, status)
    assert len(agent._failed_gotos) == MAX_FAILED_GOTOS
    turns = [entry["last_turn"] for entry in agent._failed_gotos]
    assert min(turns) == 4
    assert max(turns) == MAX_FAILED_GOTOS + 3


def test_failed_goto_memory_round_trips_and_old_file_loads(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._tiles = {59: {(5, 6)}}
    first._failed_gotos = [
        {
            "map_id": 59,
            "seed_x": 4,
            "seed_y": 6,
            "tx": 5,
            "ty": 7,
            "count": 43,
            "last_turn": 88,
        }
    ]
    snapshot = first.serialize_history()
    assert snapshot["failed_gotos"] == [[59, 4, 6, 5, 7, 43, 88]]

    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._failed_gotos == first._failed_gotos

    first._durable_memory_applied = True
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 5, "y": 6},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
            "map_name": "Mt Moon 1f",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])

    saved = load_memory_file(path)
    assert saved is not None
    assert saved["failed_gotos"] == [[59, 4, 6, 5, 7, 43, 88]]
    assert saved["tiles"]["59"] == [[5, 6]]

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._failed_gotos == first._failed_gotos

    old_path = tmp_path / "old.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(old_path))
    atomic_write_json(
        old_path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "ladders in Mt Moon",
            "walls": {"59": ["5,6,RIGHT"]},
            "world": {"59": {"name": "Mt Moon 1f"}},
            "warps": {},
            "tiles": {"59": [[5, 6]]},
            "meta": {"reached": ["get-starter"]},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(old_path)
    assert loaded is not None
    assert "failed_gotos" not in loaded

    old = make_agent()
    old._prepare_durable_memory()
    with patch.object(old, "state", return_value=state), patch.object(
        old, "emit"
    ), patch.object(old, "save_state", return_value={}):
        old._maybe_restore_durable_memory(state)
    assert old._notes == "ladders in Mt Moon"
    assert old._failed_gotos == []


def test_clear_durable_fields_drops_failed_gotos() -> None:
    agent = make_agent()
    agent._failed_gotos = [
        {
            "map_id": 59,
            "seed_x": 1,
            "seed_y": 1,
            "tx": 5,
            "ty": 7,
            "count": 1,
            "last_turn": 2,
        }
    ]
    agent._clear_durable_fields()
    assert agent._failed_gotos == []


def _stale_failed_goto(
    *,
    tx: int,
    ty: int,
    seed: tuple[int, int],
    count: int = 2,
    last_turn: int = 398,
    map_id: int = _MAP_ID,
) -> dict[str, int]:
    return {
        "map_id": map_id,
        "seed_x": seed[0],
        "seed_y": seed[1],
        "tx": tx,
        "ty": ty,
        "count": count,
        "last_turn": last_turn,
    }


def _sealed_solid_map(start: tuple[int, int] = (1, 1)) -> GridGame:
    blocked = {(x, y) for x in range(7) for y in range(7) if x in (0, 6) or y in (0, 6)}
    blocked |= {(4, 4), (4, 5), (4, 6), (5, 4), (5, 5), (5, 6), (6, 4), (6, 5)}
    return GridGame(7, 7, start=start, blocked=blocked)


def test_stale_failed_goto_for_approachable_solid_tile_is_dropped() -> None:
    agent = make_agent()
    game = GridGame(6, 8, start=(3, 5), blocked={(2, 4)})
    agent._failed_gotos = [_stale_failed_goto(tx=2, ty=4, seed=(3, 5))]

    text = _observe(agent, game, [])
    assert "FAILED GOTOS:" not in text
    assert "(2,4)" not in text
    assert agent._failed_gotos == []


def test_failed_goto_for_unreachable_tile_stays() -> None:
    agent = make_agent()
    game = _sealed_solid_map()
    agent._failed_gotos = [_stale_failed_goto(tx=5, ty=5, seed=(1, 1), count=1, last_turn=12)]

    text = _observe(agent, game, [])
    assert "FAILED GOTOS: (5,5) failed 1x (earlier)" in text
    assert len(agent._failed_gotos) == 1
    assert agent._failed_gotos[0]["tx"] == 5 and agent._failed_gotos[0]["ty"] == 5


def test_failed_goto_age_uses_turns_ago_not_cross_run_turn() -> None:
    agent = make_agent()
    game = _sealed_solid_map()
    agent._memory_turn = 20
    agent._turn_counter = 3
    agent._failed_gotos = [
        _stale_failed_goto(tx=5, ty=5, seed=(1, 1), count=3, last_turn=17)
    ]
    text = _observe(agent, game, [])
    assert "FAILED GOTOS: (5,5) failed 3x (3 turns ago)" in text
    assert "turn 17" not in text
    assert "turn 215" not in text


def test_old_memory_json_with_failed_gotos_loads_and_revalidates(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    atomic_write_json(
        path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "",
            "walls": {},
            "world": {},
            "warps": {},
            "tiles": {},
            "failed_gotos": [
                [_MAP_ID, 3, 5, 2, 4, 2, 398],
                [59, 1, 1, 5, 5, 1, 12],
            ],
            "meta": {},
            "goal": "",
        },
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    assert loaded["failed_gotos"] == [
        [_MAP_ID, 3, 5, 2, 4, 2, 398],
        [59, 1, 1, 5, 5, 1, 12],
    ]

    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 3, "y": 5},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": _MAP_ID,
            "map_name": "Route 3",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }
    agent = make_agent()
    agent._prepare_durable_memory()
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "emit"
    ), patch.object(agent, "save_state", return_value={}):
        agent._maybe_restore_durable_memory(state)
    assert [
        (entry["map_id"], entry["tx"], entry["ty"], entry["count"])
        for entry in agent._failed_gotos
    ] == [
        (_MAP_ID, 2, 4, 2),
        (59, 5, 5, 1),
    ]

    open_solid = GridGame(6, 8, start=(3, 5), blocked={(2, 4)})
    open_text = _observe(agent, open_solid, [])
    assert "FAILED GOTOS:" not in open_text
    assert [
        (entry["map_id"], entry["tx"], entry["ty"]) for entry in agent._failed_gotos
    ] == [(59, 5, 5)]


def test_arrived_adjacent_clears_failed_goto_and_does_not_record() -> None:
    agent = make_agent()
    game = GridGame(6, 8, start=(3, 5), blocked={(2, 4)})
    agent._failed_gotos = [_stale_failed_goto(tx=2, ty=4, seed=(3, 5))]

    result = _run_goto(agent, game, 2, 4)
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert result.get("no_path") is not True
    assert agent._failed_gotos == []

    fresh = make_agent()
    arrived = _run_goto(fresh, GridGame(6, 8, start=(3, 5), blocked={(2, 4)}), 2, 4)
    assert arrived.get("arrived_adjacent") is True
    assert fresh._failed_gotos == []


def test_battle_goto_does_not_record_no_path() -> None:
    agent = make_agent()
    battle_status = {"map_id": 787, "map_name": "Route 1", "battle": {"kind": "wild"}}
    with patch.object(agent, "_status", return_value=battle_status), patch.object(
        agent, "state", return_value={"pokemon": {"x": 12, "y": 36}}
    ):
        result = agent._tool_goto(8, 27)
    assert result["in_battle"] is True
    assert agent._failed_gotos == []
